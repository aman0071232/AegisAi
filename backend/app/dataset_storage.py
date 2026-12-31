"""Owner-scoped dataset storage helpers for AegisAI."""

from contextlib import contextmanager
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import HTTPException

from app.storage import download_file, upload_file, delete_file

logger = logging.getLogger(__name__)

DATASET_TYPES = {
    ".csv": "text/csv",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls": "application/vnd.ms-excel",
}

MAX_DATASET_BYTES = 25 * 1024 * 1024


def is_cloud_key(path: str) -> bool:
    return str(path).startswith("users/")


def _check_owner(key: str, user_id: int) -> None:
    if not key.startswith(f"users/{user_id}/"):
        raise HTTPException(status_code=404, detail="Dataset not found.")


def read_cloud_dataset(key: str, user_id: int) -> bytes:
    _check_owner(key, user_id)
    try:
        return download_file(key)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {
            "404", "NoSuchKey", "NotFound",
        }:
            raise HTTPException(
                status_code=404, detail="Dataset file not found in cloud storage."
            ) from error
        logger.warning("Cloud dataset read failed", exc_info=True)
        raise HTTPException(
            status_code=503, detail="Dataset storage is temporarily unavailable."
        ) from error
    except BotoCoreError as error:
        logger.warning("Cloud dataset read failed", exc_info=True)
        raise HTTPException(
            status_code=503, detail="Dataset storage is temporarily unavailable."
        ) from error


def save_cloud_dataset(content: bytes, filename: str, user_id: int) -> str:
    extension = Path(filename).suffix.lower()
    if extension not in DATASET_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported dataset format.")
    if not content:
        raise HTTPException(status_code=400, detail="The dataset is empty.")
    if len(content) > MAX_DATASET_BYTES:
        raise HTTPException(status_code=413, detail="Dataset exceeds the 25 MB limit.")
    try:
        return upload_file(content, filename, user_id, DATASET_TYPES[extension])
    except (ClientError, BotoCoreError) as error:
        logger.warning("Cloud dataset upload failed", exc_info=True)
        raise HTTPException(
            status_code=503, detail="Dataset storage is temporarily unavailable."
        ) from error


def discard_cloud_dataset(key: str, user_id: int) -> None:
    """Best-effort cleanup if a newly uploaded object cannot be registered."""
    _check_owner(key, user_id)
    try:
        delete_file(key)
    except (ClientError, BotoCoreError):
        logger.warning("Could not clean up an unregistered dataset object", exc_info=True)


@contextmanager
def local_dataset_path(path: str, user_id: int):
    """Provide a real file path for older analytics helpers.

    Existing local uploads remain readable. Cloud uploads are downloaded to a
    unique temporary directory which is removed when the request completes.
    """
    if not is_cloud_key(path):
        local_path = Path(path)
        if not local_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Legacy local dataset file is missing. Please upload it again.",
            )
        yield str(local_path)
        return

    extension = Path(path).suffix.lower()
    if extension not in DATASET_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported dataset format.")

    content = read_cloud_dataset(path, user_id)
    with TemporaryDirectory(prefix="aegisai_dataset_") as directory:
        local_path = Path(directory) / f"dataset{extension}"
        local_path.write_bytes(content)
        del content
        yield str(local_path)
