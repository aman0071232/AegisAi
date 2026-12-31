from pathlib import Path
from contextlib import ExitStack
from tempfile import TemporaryDirectory
import re
import json
from uuid import uuid4

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt

from app.database import SessionLocal
from app.models import Dataset, ModelRun, User
from app.auth import get_current_user
from app.profiler import profile_dataset, load_dataset
from app.quality import analyze_data_quality
from app.eda import analyze_eda
from app.anomaly import detect_anomalies
from app.anomaly_investigation import investigate_anomalies
from app.insights import generate_dataset_insights
from app.analyst import AnalystRequest, answer_dataset_question
from app.analytics import (
    analyze_column,
    correlation_analysis,
    dataset_summary
)
from app.agent.graph import agent
from app.cleaning import preview_cleaning, apply_cleaning
from app.report import generate_dataset_report, REPORT_DIR
from app.dataset_storage import (
    DATASET_TYPES,
    MAX_DATASET_BYTES,
    local_dataset_path,
    is_cloud_key,
    read_cloud_dataset,
    save_cloud_dataset,
    discard_cloud_dataset,
)


router = APIRouter(
    prefix="/datasets",
    tags=["Datasets"]
)


UPLOAD_DIR = Path("uploads")  # Legacy files only; new uploads live in cloud storage.

CONVERSATION_DIR = Path("conversations")
CONVERSATION_DIR.mkdir(exist_ok=True)

MAX_CONVERSATION_MESSAGES = 20


def _conversation_path(dataset_id: int, conversation_id: str) -> Path:
    safe_id = "".join(
        character
        for character in conversation_id
        if character.isalnum() or character in "-_"
    )

    if not safe_id:
        raise HTTPException(
            status_code=400,
            detail="Invalid conversation_id."
        )

    dataset_dir = CONVERSATION_DIR / str(dataset_id)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    return dataset_dir / f"{safe_id}.json"


def _load_conversation_history(
    dataset_id: int,
    conversation_id: str,
) -> list[dict[str, str]]:
    path = _conversation_path(dataset_id, conversation_id)

    if not path.exists():
        return []

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    if not isinstance(payload, list):
        return []

    history: list[dict[str, str]] = []

    for message in payload[-MAX_CONVERSATION_MESSAGES:]:
        if not isinstance(message, dict):
            continue

        role = str(message.get("role", "")).strip().lower()
        content = str(message.get("content", "")).strip()

        if role not in {"user", "assistant"} or not content:
            continue

        history.append({
            "role": role,
            "content": content,
        })

    return history


def _save_conversation_history(
    dataset_id: int,
    conversation_id: str,
    history: list[dict[str, str]],
) -> None:
    path = _conversation_path(dataset_id, conversation_id)
    trimmed = history[-MAX_CONVERSATION_MESSAGES:]
    path.write_text(
        json.dumps(trimmed, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


class CorrelationRequest(BaseModel):
    column1: str
    column2: str


class AgentRequest(BaseModel):
    question: str
    conversation_id: str | None = None


class CleaningRequest(BaseModel):
    missing_values: dict[str, str] = {}
    remove_duplicates: bool = False
    outliers: dict[str, str] = {}
    drop_columns: list[str] = []


class ForecastRequest(BaseModel):
    target_column: str = Field(min_length=1, max_length=200)
    date_column: str = Field(min_length=1, max_length=200)
    horizon: int = Field(default=30, ge=1, le=365)
    frequency: str = Field(default="auto", max_length=10)


def generate_local_analyst_answer(
    question: str,
    profile: dict,
    quality: dict,
    eda: dict,
    anomalies: dict
) -> str:
    """
    Generate a deterministic answer using only verified local analysis.

    This fallback is used when Gemini is unavailable.
    """

    question_lower = question.lower()

    rows = profile.get(
        "rows",
        eda.get("rows", 0)
    )

    columns = profile.get(
        "columns",
        eda.get("columns", 0)
    )

    numeric_columns = eda.get(
        "numeric_columns",
        []
    )

    categorical_columns = eda.get(
        "categorical_columns",
        []
    )

    missing_values = quality.get(
        "total_missing_values",
        quality.get("missing_values", 0)
    )

    duplicate_rows = quality.get(
        "duplicate_rows",
        0
    )

    quality_score = quality.get(
        "quality_score"
    )

    numeric_analysis = eda.get(
        "numeric_analysis",
        {}
    )

    categorical_analysis = eda.get(
        "categorical_analysis",
        {}
    )

    correlation_matrix = eda.get(
        "correlation_matrix",
        {}
    )

    anomaly_available = anomalies.get(
        "available",
        False
    )

    anomaly_count = anomalies.get(
        "anomalies",
        0
    )

    anomaly_percentage = anomalies.get(
        "anomaly_percentage",
        0
    )

    # =========================================================
    # DATASET OVERVIEW
    # =========================================================

    overview = (
        "### Dataset Overview\n\n"
        f"The dataset contains **{rows} rows** and "
        f"**{columns} columns**. It has "
        f"**{len(numeric_columns)} numeric columns** and "
        f"**{len(categorical_columns)} categorical columns**."
    )

    # =========================================================
    # DATA QUALITY
    # =========================================================

    quality_lines = [
        "### Data Quality",
        ""
    ]

    if quality_score is not None:
        quality_lines.append(
            f"- Data quality score: **{quality_score}%**."
        )

    quality_lines.append(
        f"- Missing values: **{missing_values}**."
    )

    quality_lines.append(
        f"- Duplicate rows: **{duplicate_rows}**."
    )

    constant_columns = quality.get(
        "constant_columns",
        []
    )

    if constant_columns:

        quality_lines.append(
            "- Constant columns:"
        )

        for column in constant_columns:

            if isinstance(column, dict):
                column_name = column.get(
                    "column",
                    column.get("name", str(column))
                )
            else:
                column_name = str(column)

            quality_lines.append(
                f"  - **{column_name}**"
            )

    high_cardinality_columns = quality.get(
        "high_cardinality_columns",
        []
    )

    if high_cardinality_columns:

        quality_lines.append(
            "- High-cardinality columns:"
        )

        for column_info in high_cardinality_columns:

            if isinstance(column_info, dict):

                column_name = column_info.get(
                    "column",
                    "Unknown"
                )

                unique_values = column_info.get(
                    "unique_values"
                )

                percentage = column_info.get(
                    "percentage"
                )

                if (
                    unique_values is not None
                    and percentage is not None
                ):

                    quality_lines.append(
                        f"  - **{column_name}** - "
                        f"{unique_values} unique values "
                        f"({percentage}%)."
                    )

                elif unique_values is not None:

                    quality_lines.append(
                        f"  - **{column_name}** - "
                        f"{unique_values} unique values."
                    )

                else:

                    quality_lines.append(
                        f"  - **{column_name}**"
                    )

            else:

                quality_lines.append(
                    f"  - **{str(column_info)}**"
                )

    # =========================================================
    # ANALYTICAL FINDINGS
    # =========================================================

    analytical_lines = [
        "### Analytical Findings",
        ""
    ]

    if numeric_analysis:

        for column, stats in list(
            numeric_analysis.items()
        )[:9]:

            mean = stats.get("mean")
            median = stats.get("median")
            minimum = stats.get("min")
            maximum = stats.get("max")

            if mean is not None:

                analytical_lines.append(
                    f"- **{column}**: "
                    f"mean = **{mean}**, "
                    f"median = **{median}**, "
                    f"minimum = **{minimum}**, "
                    f"maximum = **{maximum}**."
                )

    if categorical_analysis:

        for column, values in list(
            categorical_analysis.items()
        )[:3]:

            if not values:
                continue

            top_value = values[0]

            analytical_lines.append(
                f"- **{column}**: most frequent value is "
                f"**{top_value.get('value')}** with "
                f"**{top_value.get('count')}** records "
                f"({top_value.get('percentage')}%)."
            )

    # =========================================================
    # STRONGEST CORRELATION
    # =========================================================

    strongest_pair = None
    strongest_value = None

    for column1, relationships in correlation_matrix.items():

        if not isinstance(relationships, dict):
            continue

        for column2, value in relationships.items():

            if column1 == column2:
                continue

            if value is None:
                continue

            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                continue

            if strongest_value is None:

                strongest_pair = (
                    column1,
                    column2
                )

                strongest_value = numeric_value

            elif abs(numeric_value) > abs(strongest_value):

                strongest_pair = (
                    column1,
                    column2
                )

                strongest_value = numeric_value

    if strongest_pair is not None:

        analytical_lines.append(
            f"- Strongest observed correlation in the "
            f"available correlation matrix: "
            f"**{strongest_pair[0]}** and "
            f"**{strongest_pair[1]}** with correlation "
            f"**{round(strongest_value, 4)}**."
        )

    # =========================================================
    # ANOMALY FINDINGS
    # =========================================================

    anomaly_lines = [
        "### Anomaly Findings",
        ""
    ]

    if anomaly_available:

        anomaly_lines.append(
            f"- Isolation Forest flagged "
            f"**{anomaly_count}** records as potential anomalies."
        )

        anomaly_lines.append(
            f"- This represents **{anomaly_percentage}%** "
            f"of the analyzed rows."
        )

        anomaly_lines.append(
            "- These are model-flagged records and should be "
            "investigated rather than automatically treated as errors."
        )

    else:

        anomaly_message = anomalies.get(
            "message",
            "Anomaly detection was unavailable."
        )

        anomaly_lines.append(
            f"- Anomaly detection was unavailable: "
            f"{anomaly_message}."
        )

    # =========================================================
    # QUESTION-SPECIFIC EVIDENCE
    # =========================================================

    question_lines = [
        "### Question-Specific Evidence",
        ""
    ]

    question_has_specific_evidence = False

    if any(
        word in question_lower
        for word in [
            "quality",
            "missing",
            "duplicate",
            "clean",
            "issue"
        ]
    ):

        question_lines.append(
            f"- The available quality analysis reports "
            f"**{missing_values} missing values** and "
            f"**{duplicate_rows} duplicate rows**."
        )

        question_has_specific_evidence = True

    if any(
        word in question_lower
        for word in [
            "anomal",
            "unusual",
            "outlier",
            "strange"
        ]
    ):

        if anomaly_available:

            question_lines.append(
                f"- The anomaly detector flagged "
                f"**{anomaly_count} records** "
                f"({anomaly_percentage}% of analyzed rows)."
            )

        else:

            question_lines.append(
                "- The available analysis could not perform "
                "reliable anomaly detection."
            )

        question_has_specific_evidence = True

    if any(
        word in question_lower
        for word in [
            "correlation",
            "relationship",
            "related",
            "strongest"
        ]
    ):

        if strongest_pair is not None:

            question_lines.append(
                f"- The strongest observed correlation in "
                f"the available matrix is between "
                f"**{strongest_pair[0]}** and "
                f"**{strongest_pair[1]}**, with a correlation "
                f"of **{round(strongest_value, 4)}**."
            )

        else:

            question_lines.append(
                "- The current analysis does not contain enough "
                "numeric relationships to identify a correlation."
            )

        question_has_specific_evidence = True

    if any(
        word in question_lower
        for word in [
            "numeric",
            "number",
            "statistics",
            "mean",
            "median"
        ]
    ):

        if numeric_columns:

            question_lines.append(
                "- Available numeric columns: "
                + ", ".join(numeric_columns)
                + "."
            )

        question_has_specific_evidence = True

    if any(
        word in question_lower
        for word in [
            "categor",
            "category",
            "categories"
        ]
    ):

        if categorical_columns:

            question_lines.append(
                "- Available categorical columns: "
                + ", ".join(categorical_columns)
                + "."
            )

        question_has_specific_evidence = True

    if not question_has_specific_evidence:

        question_lines.append(
            "- The question is broad, so the response summarizes "
            "the verified dataset profile, quality, analytical "
            "findings, and anomaly detection results above."
        )

    # =========================================================
    # RECOMMENDATIONS
    # =========================================================

    recommendations = [
        "### Recommended Next Steps",
        ""
    ]

    if missing_values > 0:

        recommendations.append(
            "- Review and handle the missing values before "
            "building sensitive ML models."
        )

    if duplicate_rows > 0:

        recommendations.append(
            "- Review duplicate rows and determine whether "
            "they represent valid repeated records."
        )

    if anomaly_available and anomaly_count > 0:

        recommendations.append(
            "- Investigate the model-flagged anomaly records "
            "before removing or modifying them."
        )

    if len(recommendations) == 2:

        recommendations.append(
            "- Continue with deeper exploratory analysis or "
            "machine-learning modeling."
        )

    # =========================================================
    # FINAL RESPONSE
    # =========================================================

    header = (
        "### AegisAI Local Analysis\n\n"
        "Gemini explanation is temporarily unavailable, so "
        "this response was generated directly from AegisAI's "
        "verified statistical analysis. No new values were "
        "invented by the language model."
    )

    return "\n\n".join(
        [
            header,
            overview,
            "\n".join(quality_lines),
            "\n".join(analytical_lines),
            "\n".join(anomaly_lines),
            "\n".join(question_lines),
            "\n".join(recommendations)
        ]
    )



def _register_cloud_dataset(db, *, name: str, filename: str, content: bytes, user_id: int):
    """Register the new cloud object in PostgreSQL; clean up on DB failure."""
    cloud_key = save_cloud_dataset(content, filename, user_id)
    try:
        dataset = Dataset(
            name=name,
            file_name=filename,
            file_path=cloud_key,
            user_id=user_id,
        )
        db.add(dataset)
        db.flush()
        payload = {
            "id": dataset.id,
            "name": dataset.name,
            "file_name": dataset.file_name,
            "file_path": dataset.file_path,
        }
        db.commit()
    except Exception as error:
        db.rollback()
        discard_cloud_dataset(cloud_key, user_id)
        raise HTTPException(
            status_code=500,
            detail="Could not save dataset metadata. Please try again.",
        ) from error
    return payload


@router.post("/upload")
def upload_dataset(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
):
    filename = Path((file.filename or "").replace("\\", "/")).name
    extension = Path(filename).suffix.lower()
    if extension not in DATASET_TYPES or not Path(filename).stem:
        raise HTTPException(
            status_code=400, detail="Only CSV and Excel files are supported."
        )
    if len(filename) > 255:
        raise HTTPException(status_code=400, detail="Dataset filename is too long.")

    # Read at most one byte past the limit. No permanent local upload is made.
    try:
        content = file.file.read(MAX_DATASET_BYTES + 1)
    finally:
        file.file.close()

    db = SessionLocal()
    try:
        return _register_cloud_dataset(
            db,
            name=Path(filename).stem,
            filename=filename,
            content=content,
            user_id=current_user.id,
        )
    finally:
        db.close()


@router.get("/{dataset_id}/profile")
def get_dataset_profile(dataset_id: int, current_user: User = Depends(get_current_user)):

    db = SessionLocal()
    stack = ExitStack()

    try:

        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id
        ).first()

        if not dataset:

            raise HTTPException(
                status_code=404,
                detail="Dataset not found"
            )

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        return profile_dataset(
            source_path
        )

    finally:
        try:
            stack.close()
        finally:
            db.close()


@router.get("/{dataset_id}/quality")
def get_dataset_quality(dataset_id: int, current_user: User = Depends(get_current_user)):

    db = SessionLocal()
    stack = ExitStack()

    try:

        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id
        ).first()

        if not dataset:

            raise HTTPException(
                status_code=404,
                detail="Dataset not found"
            )

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        df = load_dataset(
            source_path
        )

        return analyze_data_quality(df)

    finally:
        try:
            stack.close()
        finally:
            db.close()


@router.get("/{dataset_id}/eda")
def get_dataset_eda(dataset_id: int, current_user: User = Depends(get_current_user)):

    db = SessionLocal()
    stack = ExitStack()

    try:

        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id
        ).first()

        if not dataset:

            raise HTTPException(
                status_code=404,
                detail="Dataset not found"
            )

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        return analyze_eda(
            source_path
        )

    finally:
        try:
            stack.close()
        finally:
            db.close()


@router.get("/{dataset_id}/anomalies")
def get_dataset_anomalies(dataset_id: int, current_user: User = Depends(get_current_user)):

    db = SessionLocal()
    stack = ExitStack()

    try:

        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id
        ).first()

        if not dataset:

            raise HTTPException(
                status_code=404,
                detail="Dataset not found"
            )

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        return detect_anomalies(
            source_path
        )

    finally:
        try:
            stack.close()
        finally:
            db.close()


@router.get("/{dataset_id}/anomalies/investigation")
def get_anomaly_investigation(
    dataset_id: int,
    limit: int = 50,
    top_drivers: int = 5,
    current_user: User = Depends(get_current_user),
):
    """Return detailed, verified anomaly investigation evidence."""
    db = SessionLocal()
    stack = ExitStack()

    try:
        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id
        ).first()

        if not dataset:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found"
            )

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        limit = max(1, min(int(limit), 200))
        top_drivers = max(1, min(int(top_drivers), 10))

        try:
            return {
                "dataset_id": dataset_id,
                "dataset_name": dataset.name,
                **investigate_anomalies(
                    file_path=source_path,
                    limit=limit,
                    top_drivers=top_drivers,
                ),
            }
        except (ValueError, FileNotFoundError) as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

    finally:
        try:
            stack.close()
        finally:
            db.close()


@router.get("/{dataset_id}/intelligence")
def get_cross_module_intelligence(dataset_id: int, current_user: User = Depends(get_current_user)):
    """Return a grounded cross-module intelligence snapshot."""
    db = SessionLocal()
    stack = ExitStack()

    try:
        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id
        ).first()

        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found")

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        try:
            profile = profile_dataset(source_path)
            df = load_dataset(source_path)
            quality = analyze_data_quality(df)
            eda = analyze_eda(source_path)
            anomalies = detect_anomalies(source_path)
            investigation = investigate_anomalies(
                file_path=source_path,
                limit=10,
                top_drivers=5,
            )
        except (ValueError, FileNotFoundError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        runs = (
            db.query(ModelRun)
            .filter(ModelRun.dataset_id == dataset_id)
            .order_by(ModelRun.created_at.desc())
            .limit(10)
            .all()
        )

        model_snapshot = []
        for run in runs:
            model_snapshot.append({
                "model_id": run.model_id,
                "model_name": run.model_name,
                "problem_type": run.problem_type,
                "target_column": run.target_column,
                "metrics": run.metrics or {},
                "feature_audit": run.feature_audit or {},
                "created_at": run.created_at.isoformat() if run.created_at else None,
            })

        numeric_analysis = eda.get("numeric_analysis", {})
        correlation = eda.get("correlation_matrix", {})
        strongest = None
        try:
            strongest = eda.get("strongest_correlation")
        except AttributeError:
            strongest = None

        findings = []
        missing = int(quality.get("total_missing_values", quality.get("missing_values", 0)) or 0)
        duplicates = int(quality.get("duplicate_rows", 0) or 0)
        anomaly_count = int(anomalies.get("anomalies", 0) or 0)
        anomaly_pct = float(anomalies.get("anomaly_percentage", 0) or 0)
        quality_score = quality.get("quality_score")

        if quality_score is not None:
            findings.append({
                "type": "quality",
                "title": "Dataset health",
                "value": float(quality_score),
                "unit": "score",
                "detail": f"{missing} missing values and {duplicates} duplicate rows detected.",
            })

        if anomaly_count:
            findings.append({
                "type": "risk",
                "title": "Anomaly signal",
                "value": anomaly_count,
                "unit": "rows",
                "detail": f"{anomaly_pct:.2f}% of rows were flagged by Isolation Forest; flags are not confirmed errors.",
            })

        if isinstance(strongest, dict) and strongest.get("column1") and strongest.get("column2"):
            findings.append({
                "type": "relationship",
                "title": "Strongest numeric relationship",
                "value": float(strongest.get("value", 0)),
                "unit": "correlation",
                "detail": f"{strongest['column1']} ↔ {strongest['column2']}.",
            })

        if not strongest and isinstance(correlation, dict):
            best = None
            for left, values in correlation.items():
                if not isinstance(values, dict):
                    continue
                for right, raw in values.items():
                    if left == right:
                        continue
                    try:
                        candidate = (abs(float(raw)), left, right, float(raw))
                    except (TypeError, ValueError):
                        continue
                    if best is None or candidate[0] > best[0]:
                        best = candidate
            if best:
                findings.append({
                    "type": "relationship",
                    "title": "Strongest numeric relationship",
                    "value": best[3],
                    "unit": "correlation",
                    "detail": f"{best[1]} ↔ {best[2]}.",
                })

        if model_snapshot:
            latest = model_snapshot[0]
            findings.append({
                "type": "model",
                "title": "Latest trained model",
                "value": latest["model_name"],
                "unit": latest["target_column"],
                "detail": f"{latest['problem_type']} model trained on {latest['target_column']}.",
            })

        top_anomalies = investigation.get("records", []) if isinstance(investigation, dict) else []

        return {
            "dataset_id": dataset_id,
            "dataset_name": dataset.name,
            "generated_at": pd.Timestamp.utcnow().isoformat(),
            "overview": {
                "rows": int(profile.get("rows", len(df))),
                "columns": int(profile.get("columns", len(df.columns))),
                "numeric_columns": eda.get("numeric_columns", []),
                "categorical_columns": eda.get("categorical_columns", []),
            },
            "quality": {
                "score": quality_score,
                "missing_values": missing,
                "duplicate_rows": duplicates,
            },
            "eda": {
                "numeric_analysis": numeric_analysis,
                "strongest_correlation": strongest,
            },
            "anomalies": {
                "available": bool(anomalies.get("available", False)),
                "count": anomaly_count,
                "percentage": anomaly_pct,
                "normal_rows": int(anomalies.get("normal_rows", 0) or 0),
            },
            "anomaly_investigation": {
                "severity_counts": investigation.get("severity_counts", {}) if isinstance(investigation, dict) else {},
                "top_records": top_anomalies[:10],
            },
            "models": model_snapshot,
            "findings": findings,
            "grounding": {
                "source": "AegisAI verified local analysis",
                "llm_used_for_numbers": False,
                "note": "Computed statistics, anomaly flags, and model metadata come from the dataset and saved model artifacts.",
            },
        }

    finally:
        try:
            stack.close()
        finally:
            db.close()


@router.get("/{dataset_id}/insights")
def get_dataset_insights(dataset_id: int, current_user: User = Depends(get_current_user)):

    db = SessionLocal()
    stack = ExitStack()

    try:

        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id
        ).first()

        if not dataset:

            raise HTTPException(
                status_code=404,
                detail="Dataset not found"
            )

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        profile = profile_dataset(
            source_path
        )

        df = load_dataset(
            source_path
        )

        quality = analyze_data_quality(df)

        eda = analyze_eda(
            source_path
        )

        anomalies = detect_anomalies(
            source_path
        )

        try:

            insights = generate_dataset_insights(
                profile=profile,
                quality=quality,
                eda=eda,
                anomalies=anomalies
            )

            source = "gemini"

        except RuntimeError as error:

            error_message = str(error).lower()

            if (
                "quota" in error_message
                or "gemini" in error_message
                or "temporarily unavailable" in error_message
            ):

                insights = generate_local_analyst_answer(
                    question=(
                        "Provide the most important verified "
                        "insights about this dataset."
                    ),
                    profile=profile,
                    quality=quality,
                    eda=eda,
                    anomalies=anomalies
                )

                source = "local_verified_analysis"

            else:
                raise

        return {
            "dataset_id": dataset_id,
            "insights": insights,
            "source": source
        }

    finally:
        try:
            stack.close()
        finally:
            db.close()


@router.post("/{dataset_id}/ask")
def ask_dataset_question(
    dataset_id: int,
    request: AnalystRequest,
    current_user: User = Depends(get_current_user),
):

    db = SessionLocal()
    stack = ExitStack()

    try:

        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id
        ).first()

        if not dataset:

            raise HTTPException(
                status_code=404,
                detail="Dataset not found"
            )

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        profile = profile_dataset(
            source_path
        )

        df = load_dataset(
            source_path
        )

        quality = analyze_data_quality(df)

        eda = analyze_eda(
            source_path
        )

        anomalies = detect_anomalies(
            source_path
        )

        try:

            answer = answer_dataset_question(
                question=request.question,
                profile=profile,
                quality=quality,
                eda=eda,
                anomalies=anomalies
            )

            source = "gemini"

        except RuntimeError as error:

            error_message = str(error).lower()

            if (
                "quota" in error_message
                or "gemini" in error_message
                or "temporarily unavailable" in error_message
            ):

                answer = generate_local_analyst_answer(
                    question=request.question,
                    profile=profile,
                    quality=quality,
                    eda=eda,
                    anomalies=anomalies
                )

                source = "local_verified_analysis"

            else:
                raise

        return {
            "dataset_id": dataset_id,
            "question": request.question,
            "answer": answer,
            "source": source
        }

    finally:
        try:
            stack.close()
        finally:
            db.close()


@router.get("/{dataset_id}/analytics/summary")
def get_dataset_summary(dataset_id: int, current_user: User = Depends(get_current_user)):

    db = SessionLocal()
    stack = ExitStack()

    try:

        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id
        ).first()

        if not dataset:

            raise HTTPException(
                status_code=404,
                detail="Dataset not found"
            )

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        return dataset_summary(
            source_path
        )

    finally:
        try:
            stack.close()
        finally:
            db.close()


@router.get("/{dataset_id}/analytics/column/{column_name}")
def get_column_analysis(
    dataset_id: int,
    column_name: str,
    current_user: User = Depends(get_current_user),
):

    db = SessionLocal()
    stack = ExitStack()

    try:

        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id
        ).first()

        if not dataset:

            raise HTTPException(
                status_code=404,
                detail="Dataset not found"
            )

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        df = load_dataset(
            source_path
        )

        try:

            return analyze_column(
                df=df,
                column=column_name
            )

        except ValueError as error:

            raise HTTPException(
                status_code=400,
                detail=str(error)
            )

    finally:
        try:
            stack.close()
        finally:
            db.close()


@router.post("/{dataset_id}/analytics/correlation")
def get_correlation(
    dataset_id: int,
    request: CorrelationRequest,
    current_user: User = Depends(get_current_user),
):

    db = SessionLocal()
    stack = ExitStack()

    try:

        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id
        ).first()

        if not dataset:

            raise HTTPException(
                status_code=404,
                detail="Dataset not found"
            )

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        df = load_dataset(
            source_path
        )

        try:

            return correlation_analysis(
                df=df,
                column1=request.column1,
                column2=request.column2
            )

        except ValueError as error:

            raise HTTPException(
                status_code=400,
                detail=str(error)
            )

    finally:
        try:
            stack.close()
        finally:
            db.close()



@router.post("/{dataset_id}/clean/preview")
def preview_dataset_cleaning(
    dataset_id: int,
    request: CleaningRequest,
    current_user: User = Depends(get_current_user),
):
    db = SessionLocal()
    stack = ExitStack()

    try:
        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id
        ).first()

        if not dataset:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found"
            )

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        try:
            return {
                "dataset_id": dataset_id,
                **preview_cleaning(
                    file_path=source_path,
                    missing_values=request.missing_values,
                    remove_duplicates=request.remove_duplicates,
                    outliers=request.outliers,
                    drop_columns=request.drop_columns,
                )
            }

        except (ValueError, FileNotFoundError) as error:
            raise HTTPException(
                status_code=400,
                detail=str(error)
            ) from error

    finally:
        try:
            stack.close()
        finally:
            db.close()



@router.post("/{dataset_id}/clean/apply")
def apply_dataset_cleaning(
    dataset_id: int,
    request: CleaningRequest,
    current_user: User = Depends(get_current_user),
):
    db = SessionLocal()
    try:
        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id,
        ).first()
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found")

        original_path = Path(dataset.file_path)
        # Modern Excel writers cannot save the legacy .xls format.
        extension = ".xlsx" if original_path.suffix.lower() == ".xls" else original_path.suffix.lower()
        cleaned_name = f"{original_path.stem}_cleaned_{dataset_id}_{uuid4().hex}{extension}"

        try:
            with local_dataset_path(dataset.file_path, current_user.id) as source_path:
                with TemporaryDirectory(prefix="aegisai_clean_") as directory:
                    output_path = Path(directory) / cleaned_name
                    result = apply_cleaning(
                        file_path=source_path,
                        output_path=str(output_path),
                        missing_values=request.missing_values,
                        remove_duplicates=request.remove_duplicates,
                        outliers=request.outliers,
                        drop_columns=request.drop_columns,
                    )
                    with output_path.open("rb") as stream:
                        content = stream.read(MAX_DATASET_BYTES + 1)

            cleaned = _register_cloud_dataset(
                db,
                name=f"{dataset.name[:247]}_cleaned",
                filename=cleaned_name,
                content=content,
                user_id=current_user.id,
            )

            return {
                "dataset_id": dataset_id,
                "cleaned_dataset_id": cleaned["id"],
                "cleaned_dataset_name": cleaned["name"],
                "message": (
                    "Cleaning applied successfully. "
                    "The original dataset was not modified. "
                    "A new cleaned dataset was created."
                ),
                **result,
                "output_path": cleaned["file_path"],
                "download_url": (
                    f"/datasets/{dataset_id}/clean/download?file={cleaned_name}"
                ),
                "workspace_url": f"/workspace?id={cleaned['id']}",
            }
        except (ValueError, FileNotFoundError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    finally:
        db.close()



@router.get("/{dataset_id}/clean/download")
def download_cleaned_dataset(
    dataset_id: int,
    file: str,
    current_user: User = Depends(get_current_user),
):
    db = SessionLocal()
    try:
        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id,
        ).first()
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found")

        original_path = Path(dataset.file_path)
        prefix = f"{original_path.stem}_cleaned_{dataset_id}"
        extension = original_path.suffix.lower()
        new_extension = ".xlsx" if extension == ".xls" else extension

        # A new cleaned result must belong to the requested source dataset,
        # match the generated filename, and have its own owner-scoped DB row.
        pattern = re.escape(prefix) + r"_[0-9a-f]{32}" + re.escape(new_extension)
        if re.fullmatch(pattern, file):
            cleaned = db.query(Dataset).filter(
                Dataset.user_id == current_user.id,
                Dataset.file_name == file,
            ).order_by(Dataset.id.desc()).first()
            if not cleaned or not is_cloud_key(cleaned.file_path):
                raise HTTPException(status_code=404, detail="Cleaned dataset not found.")
            content = read_cloud_dataset(cleaned.file_path, current_user.id)
            return Response(
                content=content,
                media_type=DATASET_TYPES[new_extension],
                headers={"Content-Disposition": f'attachment; filename="{file}"'},
            )

        # Keep previously generated local cleaned files usable when present.
        expected_name = f"{prefix}{extension}"
        if file != expected_name:
            raise HTTPException(status_code=400, detail="Invalid cleaned dataset file.")
        cleaned = db.query(Dataset).filter(
            Dataset.user_id == current_user.id,
            Dataset.file_name == expected_name,
        ).order_by(Dataset.id.desc()).first()
        output_path = UPLOAD_DIR / expected_name
        if not cleaned or not output_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Cleaned dataset not found. Apply cleaning first.",
            )
        return FileResponse(
            path=output_path,
            filename=expected_name,
            media_type=DATASET_TYPES.get(extension, "application/octet-stream"),
        )
    finally:
        db.close()


@router.get("/{dataset_id}/report")
def get_dataset_report(dataset_id: int, current_user: User = Depends(get_current_user)):
    """Generate a grounded AegisAI data-intelligence report."""
    db = SessionLocal()
    stack = ExitStack()

    try:
        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id
        ).first()

        if not dataset:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found"
            )

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        try:
            return generate_dataset_report(
                dataset_id=dataset_id,
                dataset_name=dataset.name,
                file_path=source_path,
            )
        except (ValueError, FileNotFoundError, RuntimeError) as error:
            raise HTTPException(
                status_code=500,
                detail=f"Report generation failed: {str(error)}"
            ) from error

    finally:
        try:
            stack.close()
        finally:
            db.close()


@router.get("/{dataset_id}/report/download")
def download_dataset_report(dataset_id: int, current_user: User = Depends(get_current_user)):
    """Download the most recently generated PDF report for a dataset."""
    db = SessionLocal()
    stack = ExitStack()

    try:
        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id
        ).first()

        if not dataset:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found"
            )

        safe_name = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in dataset.name
        ).strip("_") or f"dataset_{dataset_id}"

        report_path = REPORT_DIR / f"{safe_name}_{dataset_id}_report.pdf"

        if not report_path.exists():
            source_path = stack.enter_context(
                local_dataset_path(dataset.file_path, current_user.id)
            )
            try:
                generate_dataset_report(
                    dataset_id=dataset_id,
                    dataset_name=dataset.name,
                    file_path=source_path,
                )
            except (ValueError, FileNotFoundError, RuntimeError) as error:
                raise HTTPException(
                    status_code=500,
                    detail=f"Report generation failed: {str(error)}"
                ) from error

        return FileResponse(
            path=report_path,
            filename=report_path.name,
            media_type="application/pdf",
        )

    finally:
        try:
            stack.close()
        finally:
            db.close()


@router.post("/{dataset_id}/agent")
def run_agent(
    dataset_id: int,
    request: AgentRequest,
    current_user: User = Depends(get_current_user),
):

    db = SessionLocal()
    stack = ExitStack()

    try:

        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id,
            Dataset.user_id == current_user.id
        ).first()

        if not dataset:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found"
            )

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        question = request.question.strip()

        if not question:
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty."
            )

        conversation_id = (
            request.conversation_id.strip()
            if request.conversation_id
            else ""
        )

        if not conversation_id:
            conversation_id = str(uuid4())

        conversation_history = _load_conversation_history(
            dataset_id=dataset_id,
            conversation_id=conversation_id,
        )

        initial_state = {
            "dataset_id": dataset_id,
            "file_path": source_path,
            "conversation_id": conversation_id,
            "conversation_history": conversation_history,
            "question": question,
        }

        try:
            result = agent.invoke(initial_state)

        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=f"Agent execution failed: {str(error)}"
            ) from error

        answer = result.get("final_answer")

        updated_history = list(conversation_history)
        updated_history.append({
            "role": "user",
            "content": question,
        })

        if answer:
            updated_history.append({
                "role": "assistant",
                "content": str(answer),
            })

        try:
            _save_conversation_history(
                dataset_id=dataset_id,
                conversation_id=conversation_id,
                history=updated_history,
            )
        except OSError as error:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Agent completed, but conversation history "
                    f"could not be saved: {str(error)}"
                )
            ) from error

        return {
            "dataset_id": dataset_id,
            "conversation_id": conversation_id,
            "question": question,
            "planner": result.get("planner", "unknown"),
            "answer_source": result.get("answer_source", "unknown"),
            "plan": result.get("plan", []),
            "results": result.get("results", []),
            "tools_executed": len(result.get("results", [])),
            "last_tool": result.get("tool_name"),
            "last_tool_result": result.get("tool_result"),
            "answer": answer,
            "conversation_messages": len(updated_history),
            "error": result.get("error"),
        }

    finally:
        try:
            stack.close()
        finally:
            db.close()

# ============================================================
# FORECASTING
# ============================================================

def _forecast_detect_frequency(series: pd.Series) -> str:
    ordered = (
        pd.Series(pd.to_datetime(series, errors="coerce"))
        .dropna()
        .sort_values()
        .drop_duplicates()
    )

    if len(ordered) < 2:
        return "D"

    deltas = ordered.diff().dropna().dt.total_seconds() / 86400.0
    median_days = float(deltas.median()) if not deltas.empty else 1.0

    if median_days <= 1.5:
        return "D"
    if median_days <= 8:
        return "W"
    if median_days <= 32:
        return "MS"
    if median_days <= 100:
        return "QS"
    return "YS"


def _forecast_frequency_label(freq: str) -> str:
    return {
        "D": "Daily",
        "W": "Weekly",
        "MS": "Monthly",
        "M": "Monthly",
        "QS": "Quarterly",
        "YS": "Yearly",
    }.get(freq, freq)


def _prepare_forecast_series(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
    frequency: str,
) -> tuple[pd.Series, str]:
    if date_column not in df.columns:
        raise ValueError(
            f"Date column '{date_column}' was not found in the dataset."
        )

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' was not found in the dataset."
        )

    if not pd.api.types.is_numeric_dtype(df[target_column]):
        raise ValueError(
            f"Forecast target '{target_column}' must be numeric."
        )

    dates = pd.to_datetime(df[date_column], errors="coerce")
    values = pd.to_numeric(df[target_column], errors="coerce")

    working = pd.DataFrame({
        "date": dates,
        "value": values,
    }).dropna(subset=["date", "value"])

    if working.empty:
        raise ValueError(
            "No valid date/target observations are available for forecasting."
        )

    working = working.sort_values("date")

    if frequency == "auto":
        frequency = _forecast_detect_frequency(working["date"])
    else:
        frequency = frequency.upper()

    allowed = {"D", "W", "MS", "M", "QS", "YS"}
    if frequency not in allowed:
        raise ValueError(
            "Unsupported frequency. Use auto, D, W, MS, QS, or YS."
        )

    if frequency == "M":
        frequency = "MS"

    series = (
        working.set_index("date")["value"]
        .resample(frequency)
        .sum()
        .astype(float)
        .fillna(0.0)
    )

    if len(series) < 8:
        raise ValueError(
            "At least 8 time periods are required for a reliable forecast."
        )

    return series, frequency


def _fit_forecast_model(
    series: pd.Series,
) -> tuple[object, str, int]:
    n = len(series)

    if n >= 28:
        try:
            model = ExponentialSmoothing(
                series,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=7,
                initialization_method="estimated",
            ).fit(optimized=True, use_brute=True)

            return (
                model,
                "Holt-Winters additive trend + weekly seasonality",
                7,
            )
        except Exception:
            pass

    model = Holt(
        series,
        damped_trend=True,
        initialization_method="estimated",
    ).fit(optimized=True)

    return model, "Holt damped trend", 1


def _forecast_validation(
    series: pd.Series,
    seasonal_period: int,
) -> dict:
    if len(series) < 16:
        return {
            "available": False,
            "reason": "Not enough observations for a stable holdout evaluation.",
        }

    holdout = max(4, min(30, len(series) // 5))
    train = series.iloc[:-holdout]
    actual = series.iloc[-holdout:]

    try:
        if seasonal_period == 7 and len(train) >= 28:
            validation_model = ExponentialSmoothing(
                train,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=7,
                initialization_method="estimated",
            ).fit(optimized=True, use_brute=True)
        else:
            validation_model = Holt(
                train,
                damped_trend=True,
                initialization_method="estimated",
            ).fit(optimized=True)

        predicted = validation_model.forecast(holdout)

        actual_values = actual.to_numpy(dtype=float)
        predicted_values = predicted.to_numpy(dtype=float)
        errors = actual_values - predicted_values
        abs_errors = np.abs(errors)

        non_zero = np.abs(actual_values) > 1e-9

        mape = None
        if non_zero.any():
            mape = float(
                np.mean(abs_errors[non_zero] / np.abs(actual_values[non_zero]))
                * 100
            )

        return {
            "available": True,
            "holdout_periods": holdout,
            "mae": round(float(np.mean(abs_errors)), 4),
            "rmse": round(float(np.sqrt(np.mean(errors ** 2))), 4),
            "mape": round(mape, 4) if mape is not None else None,
        }

    except Exception as error:
        return {
            "available": False,
            "reason": f"Validation could not be completed: {error}",
        }


@router.get("/{dataset_id}/forecast/info")
def get_forecast_info(dataset_id: int, current_user: User = Depends(get_current_user)):
    db = SessionLocal()
    stack = ExitStack()

    try:
        dataset = (
            db.query(Dataset)
            .filter(Dataset.id == dataset_id,
            Dataset.user_id == current_user.id)
            .first()
        )

        if not dataset:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found",
            )

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        df = load_dataset(source_path)

        date_columns = []

        for column in df.columns:
            series = df[column]

            if pd.api.types.is_datetime64_any_dtype(series):
                date_columns.append(str(column))
                continue

            if not (
                pd.api.types.is_object_dtype(series)
                or pd.api.types.is_string_dtype(series)
            ):
                continue

            parsed = pd.to_datetime(
                series,
                errors="coerce",
            )

            valid_ratio = (
                float(parsed.notna().mean())
                if len(parsed)
                else 0.0
            )

            name = str(column).lower()
            name_suggests_date = (
                "date" in name
                or "time" in name
                or "timestamp" in name
            )

            if valid_ratio >= 0.8 and name_suggests_date:
                date_columns.append(str(column))

        numeric_columns = [
            str(column)
            for column in df.select_dtypes(include="number").columns
        ]

        preferred_target = next(
            (
                column
                for column in numeric_columns
                if column.lower()
                in {"sales", "revenue", "profit", "amount"}
            ),
            numeric_columns[0] if numeric_columns else None,
        )

        preferred_date = next(
            (
                column
                for column in date_columns
                if "date" in column.lower()
                or "time" in column.lower()
            ),
            date_columns[0] if date_columns else None,
        )

        return {
            "dataset_id": dataset_id,
            "dataset_name": dataset.name,
            "rows": int(len(df)),
            "date_columns": date_columns,
            "numeric_columns": numeric_columns,
            "recommended_date_column": preferred_date,
            "recommended_target_column": preferred_target,
            "supported_frequencies": [
                {"value": "auto", "label": "Auto detect"},
                {"value": "D", "label": "Daily"},
                {"value": "W", "label": "Weekly"},
                {"value": "MS", "label": "Monthly"},
                {"value": "QS", "label": "Quarterly"},
                {"value": "YS", "label": "Yearly"},
            ],
        }

    finally:
        try:
            stack.close()
        finally:
            db.close()


@router.post("/{dataset_id}/forecast")
def forecast_dataset(
    dataset_id: int,
    request: ForecastRequest,
    current_user: User = Depends(get_current_user),
):
    db = SessionLocal()
    stack = ExitStack()

    try:
        dataset = (
            db.query(Dataset)
            .filter(Dataset.id == dataset_id,
            Dataset.user_id == current_user.id)
            .first()
        )

        if not dataset:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found",
            )

        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        try:
            df = load_dataset(source_path)

            series, frequency = _prepare_forecast_series(
                df=df,
                date_column=request.date_column,
                target_column=request.target_column,
                frequency=request.frequency,
            )

            model, model_name, seasonal_period = _fit_forecast_model(series)

            validation = _forecast_validation(
                series,
                seasonal_period,
            )

            forecast_values = model.forecast(request.horizon)

            historical_tail = series.tail(
                min(120, len(series))
            )

            historical = [
                {
                    "date": index.strftime("%Y-%m-%d"),
                    "value": round(float(value), 4),
                }
                for index, value in historical_tail.items()
            ]

            forecast = [
                {
                    "date": index.strftime("%Y-%m-%d"),
                    "value": round(float(value), 4),
                }
                for index, value in forecast_values.items()
            ]

            forecast_array = np.asarray(
                forecast_values,
                dtype=float,
            )

            last_observed = float(series.iloc[-1])

            first_forecast = float(
                forecast_array[0]
            )

            change_vs_last = (
                (
                    first_forecast - last_observed
                )
                / abs(last_observed)
                * 100
            ) if last_observed != 0 else 0.0

            return {
                "dataset_id": dataset_id,
                "dataset_name": dataset.name,
                "status": "completed",
                "target_column": request.target_column,
                "date_column": request.date_column,
                "frequency": frequency,
                "frequency_label": _forecast_frequency_label(
                    frequency
                ),
                "horizon": request.horizon,
                "model": model_name,
                "training_periods": int(len(series)),
                "training_start": series.index.min().strftime(
                    "%Y-%m-%d"
                ),
                "training_end": series.index.max().strftime(
                    "%Y-%m-%d"
                ),
                "seasonal_period": (
                    seasonal_period
                    if seasonal_period > 1
                    else None
                ),
                "validation": validation,
                "summary": {
                    "last_observed": round(
                        last_observed,
                        4,
                    ),
                    "forecast_mean": round(
                        float(np.mean(forecast_array)),
                        4,
                    ),
                    "forecast_min": round(
                        float(np.min(forecast_array)),
                        4,
                    ),
                    "forecast_max": round(
                        float(np.max(forecast_array)),
                        4,
                    ),
                    "change_vs_last_observed": round(
                        float(change_vs_last),
                        4,
                    ),
                },
                "historical": historical,
                "forecast": forecast,
            }

        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=f"Forecast generation failed: {str(error)}",
            ) from error

    finally:
        try:
            stack.close()
        finally:
            db.close()
