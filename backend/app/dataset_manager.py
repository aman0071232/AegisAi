"""Authenticated dataset library, downloads and durable cloud deletion."""

import logging
import re
from pathlib import Path
from urllib.parse import quote

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.database import get_db
from app.dataset_storage import (
    DATASET_TYPES,
    MAX_DATASET_BYTES,
    is_cloud_key,
    read_cloud_dataset,
)
from app.model_storage import is_cloud_model, model_object_key
from app.models import Dataset, ModelRun, MonitoringRun, StorageCleanup, User
from app.storage import delete_file

router = APIRouter(prefix="/datasets", tags=["Dataset Management"])
logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BACKEND_DIR / "uploads"
CLEANUP_BATCH = 20
UUID_PATTERN = (
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
    r"[0-9a-f]{4}-[0-9a-f]{12}"
)


class RenameRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)


def _owned_dataset(db: Session, user_id: int, dataset_id: int, lock=False):
    query = db.query(Dataset).filter(
        Dataset.id == dataset_id,
        Dataset.user_id == user_id,
    )
    if lock:
        query = query.with_for_update()

    dataset = query.first()
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return dataset


def _dataset_key_is_valid(key: str, user_id: int) -> bool:
    return bool(re.fullmatch(
        rf"users/{user_id}/[0-9a-f]{{32}}\.(csv|xlsx|xls)", key
    ))


def _cleanup_key_is_valid(key: str, user_id: int, dataset_id: int) -> bool:
    if _dataset_key_is_valid(key, user_id):
        return True
    return bool(re.fullmatch(
        rf"models/users/{user_id}/datasets/{dataset_id}/{UUID_PATTERN}\.joblib",
        key,
    ))


def _pending_count(db: Session, user_id: int) -> int:
    return db.query(StorageCleanup).filter(
        StorageCleanup.user_id == user_id
    ).count()


def _object_is_referenced(db: Session, key: str) -> bool:
    return bool(
        db.query(Dataset.id).filter(Dataset.file_path == key).first()
        or db.query(ModelRun.id).filter(ModelRun.model_path == key).first()
    )


def _process_cleanup(db: Session, user_id: int) -> int:
    """Retry a bounded batch of the user's queued, unreferenced objects.

    Each entry is committed individually. Missing objects are safe to delete
    again. Failed entries remain in PostgreSQL for future retry.
    """
    ids = [
        row[0] for row in
        db.query(StorageCleanup.id)
        .filter(StorageCleanup.user_id == user_id)
        .order_by(StorageCleanup.id)
        .limit(CLEANUP_BATCH)
        .all()
    ]
    # Release the read transaction before acquiring individual row locks.
    db.rollback()

    for job_id in ids:
        try:
            job = (
                db.query(StorageCleanup)
                .filter(
                    StorageCleanup.id == job_id,
                    StorageCleanup.user_id == user_id,
                )
                .with_for_update(skip_locked=True)
                .first()
            )
            if job is None:
                db.rollback()
                continue

            key = job.object_key
            if (
                not _cleanup_key_is_valid(key, user_id, job.dataset_id)
                or _object_is_referenced(db, key)
            ):
                logger.warning("Unsafe or still-referenced cleanup entry %s", job_id)
                db.rollback()
                continue

            try:
                delete_file(key)
            except ClientError as exc:
                code = str(exc.response.get("Error", {}).get("Code", ""))
                if code not in {"404", "NoSuchKey", "NotFound"}:
                    raise

            db.delete(job)
            db.commit()
        except (BotoCoreError, ClientError, SQLAlchemyError):
            db.rollback()
            logger.warning("Storage cleanup entry %s will need retry", job_id,
                           exc_info=True)

    return _pending_count(db, user_id)


def _try_cleanup(db: Session, user_id: int):
    # The dataset deletion has already committed at this point. Never tell the
    # client deletion rolled back merely because object cleanup is unavailable.
    try:
        return _process_cleanup(db, user_id)
    except Exception:
        db.rollback()
        logger.exception("Could not finish queued cloud cleanup")
        return None


def _cleanup_message(pending):
    if pending is None:
        return "Cloud cleanup could not be verified. Refresh and retry cleanup."
    if pending:
        return f"{pending} cloud file(s) still queued for deletion. Retry cleanup."
    return "Cloud cleanup completed."


@router.get("")
def list_datasets(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    datasets = (
        db.query(Dataset)
        .filter(Dataset.user_id == current_user.id)
        .order_by(Dataset.created_at.desc(), Dataset.id.desc())
        .all()
    )
    return {
        "total": len(datasets),
        "pending_cleanup": _pending_count(db, current_user.id),
        "datasets": [
            {
                "id": dataset.id,
                "name": dataset.name,
                "file_name": dataset.file_name,
                "created_at": dataset.created_at,
                "storage": "cloud" if is_cloud_key(dataset.file_path) else "local",
            }
            for dataset in datasets
        ],
    }


@router.patch("/{dataset_id}/name")
def rename_dataset(
    dataset_id: int,
    request: RenameRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = _owned_dataset(db, current_user.id, dataset_id, lock=True)
    name = request.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Dataset name cannot be empty")

    dataset.name = name
    try:
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail="Could not rename dataset") from exc

    return {"message": "Dataset renamed successfully", "id": dataset_id, "name": name}


def _read_legacy_dataset(path: str) -> bytes:
    """Read only files inside this backend's legacy uploads directory."""
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = BACKEND_DIR / candidate
    try:
        candidate = candidate.resolve()
        if not candidate.is_relative_to(UPLOAD_DIR.resolve()) or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Legacy dataset file not found")
        with candidate.open("rb") as stream:
            return stream.read(MAX_DATASET_BYTES + 1)
    except OSError as exc:
        raise HTTPException(status_code=404, detail="Legacy dataset file not available") from exc


@router.get("/{dataset_id}/download")
def download_dataset(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = _owned_dataset(db, current_user.id, dataset_id)
    extension = Path(dataset.file_path).suffix.lower()
    if extension not in DATASET_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported dataset format")

    if is_cloud_key(dataset.file_path):
        if not _dataset_key_is_valid(dataset.file_path, current_user.id):
            raise HTTPException(status_code=404, detail="Dataset not found")
        content = read_cloud_dataset(dataset.file_path, current_user.id)
    else:
        content = _read_legacy_dataset(dataset.file_path)
    if len(content) > MAX_DATASET_BYTES:
        raise HTTPException(status_code=413, detail="Dataset exceeds the 25 MB download limit")

    filename = Path(dataset.file_name.replace("\\", "/")).name
    if not filename or Path(filename).suffix.lower() != extension:
        filename = f"dataset-{dataset.id}{extension}"

    disposition = (
        f'attachment; filename="dataset-{dataset.id}{extension}"; '
        f"filename*=UTF-8''{quote(filename, safe='')}"
    )
    return Response(
        content=content,
        media_type=DATASET_TYPES[extension],
        headers={"Content-Disposition": disposition, "Cache-Control": "private, no-store"},
    )


@router.post("/cleanup/retry")
def retry_cleanup(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    pending = _try_cleanup(db, current_user.id)
    return {
        "pending_cleanup": pending,
        "cleanup_complete": pending == 0,
        "message": _cleanup_message(pending),
    }


@router.delete("/{dataset_id}")
def delete_dataset(
    dataset_id: int,
    confirm: bool = False,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete only the authenticated user's dataset and linked run records."""
    if not confirm:
        raise HTTPException(status_code=400, detail="Deletion confirmation is required")

    user_id = current_user.id
    dataset = _owned_dataset(db, user_id, dataset_id, lock=True)
    model_runs = db.query(ModelRun).filter(ModelRun.dataset_id == dataset_id).all()

    keys = set()
    legacy_files = 0

    if is_cloud_key(dataset.file_path):
        if not _dataset_key_is_valid(dataset.file_path, user_id):
            raise HTTPException(status_code=409, detail="Dataset storage ownership could not be verified")
        # Don't delete a physical object still referenced by another dataset.
        if db.query(Dataset.id).filter(
            Dataset.file_path == dataset.file_path, Dataset.id != dataset_id
        ).first():
            raise HTTPException(status_code=409, detail="Dataset file is shared by another record")
        keys.add(dataset.file_path)
    else:
        legacy_files += 1

    for run in model_runs:
        if not is_cloud_model(run.model_path):
            legacy_files += 1
            continue
        try:
            expected = model_object_key(user_id, dataset_id, run.model_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail="Saved model identifier is invalid") from exc
        if run.model_path != expected:
            raise HTTPException(status_code=409, detail="Saved model ownership could not be verified")
        if db.query(ModelRun.id).filter(
            ModelRun.model_path == expected, ModelRun.id != run.id
        ).first():
            raise HTTPException(status_code=409, detail="Model file is shared by another record")
        keys.add(expected)

    model_count = len(model_runs)

    try:
        # Record cleanup obligations and delete database metadata in one
        # transaction. Never delete cloud files while this commit is uncertain.
        for key in sorted(keys):
            db.add(StorageCleanup(
                user_id=user_id,
                dataset_id=dataset_id,
                object_key=key,
            ))
        # Explicit child deletes also preserve compatibility with older schemas.
        db.query(MonitoringRun).filter(
            MonitoringRun.dataset_id == dataset_id
        ).delete(synchronize_session=False)
        db.query(ModelRun).filter(
            ModelRun.dataset_id == dataset_id
        ).delete(synchronize_session=False)
        db.delete(dataset)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Dataset deletion transaction did not complete")
        raise HTTPException(
            status_code=500,
            detail="Dataset deletion was not confirmed. Refresh your dataset list.",
        ) from exc

    pending = _try_cleanup(db, user_id)
    return {
        "deleted": True,
        "dataset_id": dataset_id,
        "models_deleted": model_count,
        "legacy_files_retained": legacy_files,
        "pending_cleanup": pending,
        "cleanup_complete": pending == 0,
        "message": f"Dataset and {model_count} model record(s) deleted. "
                   + _cleanup_message(pending),
    }
