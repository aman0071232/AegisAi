from __future__ import annotations

import logging
from time import perf_counter
from pathlib import Path
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models import Dataset, ModelRun, User
from app.auth import get_current_user
from app.dataset_storage import local_dataset_path
from app.model_storage import (
    save_trained_model, discard_trained_model, model_object_key,
)
from app.ml_engine import (
    load_dataset,
    load_model,
    train_models,
    is_identifier_like_column,
    is_date_like_column,
)
from app.shap_engine import explain_dataframe, explain_model

logger = logging.getLogger("uvicorn.error")

router = APIRouter(
    prefix="/datasets",
    tags=["Machine Learning"],
)


class MLTrainRequest(BaseModel):
    target_column: str = Field(
        min_length=1,
        max_length=200,
    )
    test_size: float = Field(
        default=0.2,
        ge=0.1,
        le=0.4,
    )


class MLPredictRequest(BaseModel):
    model_id: str = Field(
        min_length=1,
        max_length=200,
    )
    features: dict[str, Any] = Field(
        default_factory=dict,
    )


def get_dataset_or_404(
    db: Session,
    dataset_id: int,
    user_id: int,
) -> Dataset:
    dataset = (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id, Dataset.user_id == user_id)
        .first()
    )

    if not dataset:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found.",
        )

    return dataset


def ensure_model_belongs_to_dataset(db: Session, dataset_id: int, model_id: str) -> ModelRun:
    run = db.query(ModelRun).filter(
        ModelRun.dataset_id == dataset_id,
        ModelRun.model_id == model_id,
    ).first()
    if run is None:
        raise HTTPException(
            status_code=404, detail="Trained model not found for this dataset."
        )
    return run


def normalize_prediction(
    value: Any,
) -> Any:
    """
    Convert NumPy / pandas scalar values into
    JSON-compatible Python values.
    """

    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass

    if isinstance(value, float):
        return round(value, 6)

    if isinstance(value, int):
        return value

    return value


def is_date_feature(
    column_name: str,
) -> tuple[str, str] | None:
    """
    Detect engineered date feature names.

    Examples:

    Order_Date__year
    Order_Date__month
    Order_Date__day
    Order_Date__day_of_week
    Order_Date__quarter
    """

    suffixes = (
        "year",
        "month",
        "day",
        "day_of_week",
        "quarter",
    )

    for suffix in suffixes:
        marker = f"__{suffix}"

        if column_name.endswith(marker):
            original_column = column_name[
                : -len(marker)
            ]

            return (
                original_column,
                suffix,
            )

    return None


def expand_date_features(
    features: dict[str, Any],
    expected_columns: list[str],
) -> dict[str, Any]:
    """
    Convert normal date inputs into the engineered date
    features expected by the trained model.

    Example input:

        Order_Date = "2026-01-15"

    becomes:

        Order_Date__year = 2026
        Order_Date__month = 1
        Order_Date__day = 15
        Order_Date__day_of_week = 3
        Order_Date__quarter = 1
    """

    expanded = dict(features)

    date_columns: set[str] = set()

    for expected_column in expected_columns:
        parsed = is_date_feature(
            expected_column
        )

        if parsed:
            original_column, _ = parsed
            date_columns.add(original_column)

    for date_column in date_columns:
        if date_column not in features:
            continue

        raw_value = features.get(
            date_column
        )

        if raw_value is None:
            continue

        parsed_date = pd.to_datetime(
            raw_value,
            errors="coerce",
        )

        if pd.isna(parsed_date):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid date value for "
                    f"'{date_column}': {raw_value}"
                ),
            )

        expanded[
            f"{date_column}__year"
        ] = int(parsed_date.year)

        expanded[
            f"{date_column}__month"
        ] = int(parsed_date.month)

        expanded[
            f"{date_column}__day"
        ] = int(parsed_date.day)

        expanded[
            f"{date_column}__day_of_week"
        ] = int(parsed_date.dayofweek)

        expanded[
            f"{date_column}__quarter"
        ] = int(parsed_date.quarter)

        # The raw date column itself is not required by the
        # trained preprocessing pipeline when date expansion
        # was performed during training.
        expanded.pop(
            date_column,
            None,
        )

    return expanded


def get_expected_model_columns(
    model: Any,
) -> list[str]:
    """
    Retrieve the columns that the trained preprocessing
    pipeline expects before transformation.
    """

    if not hasattr(
        model,
        "named_steps",
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "The saved model is not a supported "
                "AegisAI preprocessing pipeline."
            ),
        )

    if "preprocessor" not in model.named_steps:
        raise HTTPException(
            status_code=400,
            detail=(
                "The saved model does not contain the "
                "expected preprocessing pipeline."
            ),
        )

    preprocessor = model.named_steps[
        "preprocessor"
    ]

    if not hasattr(
        preprocessor,
        "feature_names_in_",
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "The saved model does not contain "
                "feature metadata required for prediction."
            ),
        )

    return [
        str(column)
        for column in preprocessor.feature_names_in_
    ]


def build_prediction_dataframe(
    features: dict[str, Any],
    expected_columns: list[str],
) -> pd.DataFrame:
    """
    Build a single-row dataframe using exactly the columns
    expected by the trained preprocessing pipeline.

    Missing values are represented by None so the trained
    imputation pipeline can handle them.
    """

    row: dict[str, Any] = {}

    for column in expected_columns:
        row[column] = features.get(
            column,
            None,
        )

    return pd.DataFrame(
        [row],
        columns=expected_columns,
    )


def _scenario_default(series: pd.Series, kind: str) -> str | None:
    """Use observed values only. An even-size sample uses its lower middle value."""
    values = series.dropna()
    if values.empty:
        return None
    if kind == "numeric":
        if pd.api.types.is_bool_dtype(values):
            return str(int(values.value_counts().index[0]))
        if pd.api.types.is_complex_dtype(values):
            return None
        values = values[values.abs() < float("inf")]
        if values.empty:
            return None
        return str(values.quantile(0.5, interpolation="lower"))
    if kind == "date" or is_date_like_column(values):
        dates = pd.to_datetime(values, format="mixed", errors="coerce", utc=True).dropna()
        if dates.empty:
            return None
        return dates.quantile(0.5, interpolation="lower").date().isoformat()
    labels = values.astype(str)
    labels = labels[labels.str.strip().ne("")]
    return str(labels.value_counts().index[0]) if not labels.empty else None


@router.get("/{dataset_id}/ml/info")
def get_ml_info(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
):
    """
    Return information required by the ML Model Lab:

    - available columns
    - data types
    - missing values
    - unique values
    - possible target candidates
    """

    db = SessionLocal()
    stack = ExitStack()

    try:
        dataset = get_dataset_or_404(db, dataset_id, current_user.id)
        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        try:
            df = load_dataset(
                source_path,
            )

        except Exception as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

        columns: list[dict[str, Any]] = []

        for column in df.columns:
            series = df[column]

            if series.dtype.kind in "biufc":
                data_type = "numeric"

            elif (
                str(series.dtype)
                == "datetime64[ns]"
                or "datetime"
                in str(
                    series.dtype
                ).lower()
            ):
                data_type = "date"

            else:
                data_type = "categorical"

            unique_count = int(
                series.nunique(
                    dropna=True,
                )
            )

            columns.append(
                {
                    "name": str(column),
                    "type": data_type,
                    "default_value": _scenario_default(series, data_type),
                    "rows": int(
                        len(df)
                    ),
                    "missing": int(
                        series.isna().sum()
                    ),
                    "unique_values": unique_count,
                    "unique_percentage": round(
                        (
                            unique_count
                            / len(df)
                            * 100
                            if len(df)
                            else 0
                        ),
                        2,
                    ),
                }
            )

        numeric_columns = [
            item["name"]
            for item in columns
            if item["type"] == "numeric"
        ]

        categorical_columns = [
            item["name"]
            for item in columns
            if item["type"] == "categorical"
        ]

        date_columns = [
            item["name"]
            for item in columns
            if item["type"] == "date"
        ]

        target_candidates = []

        for item in columns:
            unique_count = item["unique_values"]
            series = df[item["name"]]
            if is_identifier_like_column(series) or is_date_like_column(series):
                continue
            if unique_count <= 20 and unique_count >= 2:
                if int(series.value_counts(dropna=True).min()) < 2:
                    continue

            if (
                item["type"]
                == "categorical"
                and 2 <= unique_count <= 20
            ):
                target_candidates.append(
                    {
                        "name": item["name"],
                        "reason": (
                            "Categorical target with "
                            "a manageable number of classes."
                        ),
                        "suggested_problem_type": (
                            "classification"
                        ),
                    }
                )

            elif (
                item["type"] == "numeric"
                and unique_count >= 2
            ):
                if unique_count <= 20:
                    suggested_type = (
                        "classification"
                    )

                    reason = (
                        "Numeric target with relatively "
                        "few unique values."
                    )

                else:
                    suggested_type = (
                        "regression"
                    )

                    reason = (
                        "Numeric target with many "
                        "unique values."
                    )

                target_candidates.append(
                    {
                        "name": item["name"],
                        "reason": reason,
                        "suggested_problem_type": (
                            suggested_type
                        ),
                    }
                )

        return {
            "dataset_id": dataset_id,
            "dataset_name": dataset.name,
            "rows": int(
                len(df)
            ),
            "columns": int(
                len(df.columns)
            ),
            "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
            "date_columns": date_columns,
            "columns_info": columns,
            "target_candidates": target_candidates,
        }

    finally:
        try:
            stack.close()
        finally:
            db.close()


def _discard_unregistered_training_artifacts(
    user_id: int,
    dataset_id: int,
    uploaded_models: list[tuple[str, str]],
) -> None:
    """Do not delete a cloud object if a database commit may have succeeded.

    A fresh session verifies the registration outcome before cleanup. If the
    database cannot be queried, retain the private artifacts for reconciliation.
    """
    if not uploaded_models:
        return
    try:
        with SessionLocal() as check_db:
            registered = {
                row[0] for row in check_db.query(ModelRun.model_id)
                .filter(ModelRun.model_id.in_([mid for mid, _ in uploaded_models]))
                .all()
            }
    except Exception:
        logger.exception(
            "[ML %s] Could not confirm registration; retaining candidate artifacts",
            dataset_id,
        )
        return

    for model_id, key in uploaded_models:
        if model_id in registered:
            continue
        try:
            discard_trained_model(key, user_id, dataset_id, model_id)
        except Exception:
            logger.exception("[ML %s] Artifact cleanup failed for %s", dataset_id, model_id)


@router.post("/{dataset_id}/ml/train")
def train_ml_models(
    dataset_id: int,
    request: MLTrainRequest,
    current_user: User = Depends(get_current_user),
):
    """Use separate, short DB sessions around long training and storage work."""
    user_id = current_user.id
    uploaded_models: list[tuple[str, str]] = []
    committed = False
    started = perf_counter()

    try:
        # Only read scalar metadata, then release the connection before doing
        # any cloud file I/O or CPU-intensive training.
        with SessionLocal() as read_db:
            dataset = get_dataset_or_404(read_db, dataset_id, user_id)
            dataset_name = dataset.name
            dataset_path = dataset.file_path

        logger.info("[ML %s] Downloading dataset; target=%s; no open training DB transaction",
                    dataset_id, request.target_column)

        with local_dataset_path(dataset_path, user_id) as source_path:
            with TemporaryDirectory(prefix="aegisai_training_") as artifact_dir:
                logger.info("[ML %s] Dataset ready; training models", dataset_id)
                try:
                    result = train_models(
                        file_path=source_path,
                        target_column=request.target_column,
                        test_size=request.test_size,
                        output_dir=artifact_dir,
                    )
                except HTTPException:
                    raise
                except ValueError as error:
                    raise HTTPException(status_code=400, detail=str(error)) from error
                except FileNotFoundError as error:
                    raise HTTPException(status_code=404, detail=str(error)) from error
                except Exception as error:
                    logger.exception("[ML %s] Training failed", dataset_id)
                    raise HTTPException(
                        status_code=500, detail="Model training failed. Check the backend logs."
                    ) from error

                records = []
                for trained_model in result.get("models", []):
                    model_id = str(trained_model.get("model_id", "")).strip()
                    if not model_id:
                        raise RuntimeError("Training returned an invalid model identifier.")

                    local_path = Path(artifact_dir) / f"{model_id}.joblib"
                    expected_key = model_object_key(user_id, dataset_id, model_id)
                    # Track the candidate key before upload: the object may
                    # exist even if a network error interrupts the response.
                    uploaded_models.append((model_id, expected_key))
                    logger.info("[ML %s] Uploading %s (%.2f MiB)",
                                dataset_id, trained_model["model_name"],
                                local_path.stat().st_size / (1024 * 1024))
                    upload_start = perf_counter()
                    cloud_key = save_trained_model(
                        local_path, user_id, dataset_id, model_id
                    )
                    if cloud_key != expected_key:
                        raise RuntimeError("Unexpected model storage key.")
                    trained_model["model_path"] = cloud_key
                    logger.info("[ML %s] Model upload completed in %.2fs",
                                dataset_id, perf_counter() - upload_start)

                    records.append({
                        "dataset_id": dataset_id,
                        "model_id": model_id,
                        "model_name": str(trained_model.get("model_name", model_id)),
                        "problem_type": str(result.get("problem_type", "unknown")),
                        "target_column": str(result.get("target_column", request.target_column)),
                        "metrics": trained_model.get("metrics", {}),
                        "feature_importance": trained_model.get("feature_importance", []),
                        "feature_audit": result.get("feature_audit", {}),
                        "model_path": cloud_key,
                        "training_rows": int(result.get("training_rows", 0)),
                        "testing_rows": int(result.get("testing_rows", 0)),
                    })

                best_model = result.get("best_model")
                if isinstance(best_model, dict):
                    for model_id, cloud_key in uploaded_models:
                        if best_model.get("model_id") == model_id:
                            best_model["model_path"] = cloud_key
                            break

        if not records:
            raise HTTPException(status_code=500, detail="Training returned no models.")

        # All fitting, serialization, and uploads have finished. Open a fresh
        # transaction for the short metadata write and re-check ownership.
        logger.info("[ML %s] Saving %s model records in a fresh DB transaction",
                    dataset_id, len(records))
        try:
            with SessionLocal() as write_db:
                latest_dataset = (
                    write_db.query(Dataset)
                    .filter(Dataset.id == dataset_id, Dataset.user_id == user_id)
                    .with_for_update()
                    .first()
                )
                if latest_dataset is None or latest_dataset.file_path != dataset_path:
                    raise HTTPException(
                        status_code=409,
                        detail="Dataset was deleted or changed during training. Train again on an available dataset.",
                    )
                dataset_name = latest_dataset.name
                write_db.add_all([ModelRun(**record) for record in records])
                write_db.commit()
                committed = True

        except HTTPException:
            raise
        except Exception as error:
            logger.exception("[ML %s] Could not confirm model registration", dataset_id)
            raise HTTPException(
                status_code=503,
                detail="Could not confirm model registration. Check model history before retrying.",
            ) from error

        logger.info("[ML %s] Completed in %.2fs; %s models registered",
                    dataset_id, perf_counter() - started, len(records))
        return {
            "dataset_id": dataset_id,
            "dataset_name": dataset_name,
            "status": "completed",
            "history_saved": len(records),
            **result,
        }

    finally:
        if not committed:
            _discard_unregistered_training_artifacts(
                user_id, dataset_id, uploaded_models
            )


@router.get("/{dataset_id}/ml/history")
def get_model_history(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
):
    """
    Return model-training history stored in PostgreSQL for a dataset.

    Results are ordered newest-first and include the searchable
    training metadata required by the Model Lab / Model Registry UI.
    """

    db = SessionLocal()

    try:
        dataset = get_dataset_or_404(db, dataset_id, current_user.id)

        runs = (
            db.query(ModelRun)
            .filter(ModelRun.dataset_id == dataset_id)
            .order_by(ModelRun.created_at.desc())
            .all()
        )

        return {
            "dataset_id": dataset_id,
            "dataset_name": dataset.name,
            "count": len(runs),
            "models": [
                {
                    "id": run.id,
                    "model_id": run.model_id,
                    "model_name": run.model_name,
                    "problem_type": run.problem_type,
                    "target_column": run.target_column,
                    "metrics": run.metrics,
                    "feature_importance": run.feature_importance,
                    "feature_audit": run.feature_audit,
                    "model_path": run.model_path,
                    "training_rows": run.training_rows,
                    "testing_rows": run.testing_rows,
                    "created_at": (
                        run.created_at.isoformat()
                        if run.created_at
                        else None
                    ),
                }
                for run in runs
            ],
        }

    finally:
        db.close()


@router.post("/{dataset_id}/ml/predict")
def predict_with_model(
    dataset_id: int,
    request: MLPredictRequest,
    current_user: User = Depends(get_current_user),
):
    """
    Generate a prediction using an already-trained model.

    The API accepts normal dataset feature names.

    Example:

        {
            "Order_Date": "2026-01-15"
        }

    If the model was trained with date feature engineering,
    AegisAI automatically creates:

        Order_Date__year
        Order_Date__month
        Order_Date__day
        Order_Date__day_of_week
        Order_Date__quarter
    """

    db = SessionLocal()
    stack = ExitStack()

    try:
        dataset = get_dataset_or_404(db, dataset_id, current_user.id)
        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        try:
            original_df = load_dataset(
                source_path,
            )

        except Exception as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

        if not request.features:
            raise HTTPException(
                status_code=400,
                detail=(
                    "At least one feature value "
                    "is required."
                ),
            )

        model_run = ensure_model_belongs_to_dataset(db, dataset_id, request.model_id)

        try:
            model = load_model(
                request.model_id,
                model_run.model_path,
                user_id=current_user.id,
                dataset_id=dataset_id,
            )

        except HTTPException:
            raise

        except FileNotFoundError as error:
            raise HTTPException(
                status_code=404,
                detail=str(error),
            ) from error

        except Exception as error:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Unable to load the saved model: "
                    f"{str(error)}"
                ),
            ) from error

        if not hasattr(
            model,
            "predict",
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "The saved model does not support "
                    "prediction."
                ),
            )

        expected_columns = (
            get_expected_model_columns(
                model
            )
        )

        # --------------------------------------------------
        # Accept both:
        #
        # 1. Original dataset columns
        # 2. Already-engineered model columns
        #
        # This makes the API flexible while the frontend
        # can continue using normal human-readable columns.
        # --------------------------------------------------

        allowed_original_columns = {
            str(column)
            for column in original_df.columns
        }

        allowed_engineered_columns = set(
            expected_columns
        )

        unknown_features = [
            key
            for key in request.features
            if (
                key
                not in allowed_original_columns
                and key
                not in allowed_engineered_columns
            )
        ]

        if unknown_features:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": (
                        "One or more supplied features "
                        "do not exist in the dataset or "
                        "trained model."
                    ),
                    "unknown_features": (
                        unknown_features
                    ),
                },
            )

        # --------------------------------------------------
        # Expand raw date columns into the exact engineered
        # features used during model training.
        # --------------------------------------------------

        expanded_features = (
            expand_date_features(
                request.features,
                expected_columns,
            )
        )

        # --------------------------------------------------
        # Build a dataframe using EXACTLY the columns that
        # the saved preprocessor expects.
        # --------------------------------------------------

        input_df = build_prediction_dataframe(
            expanded_features,
            expected_columns,
        )

        # --------------------------------------------------
        # Make sure datetime values are converted where the
        # model expects an original date column.
        # --------------------------------------------------

        for column in input_df.columns:
            if column not in original_df.columns:
                continue

            original_series = (
                original_df[column]
            )

            is_datetime = (
                str(
                    original_series.dtype
                )
                == "datetime64[ns]"
                or "datetime"
                in str(
                    original_series.dtype
                ).lower()
            )

            if is_datetime:
                input_df[column] = pd.to_datetime(
                    input_df[column],
                    errors="coerce",
                )

        # --------------------------------------------------
        # Predict.
        # --------------------------------------------------

        try:
            predictions = model.predict(
                input_df,
            )

        except Exception as error:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Prediction failed. "
                    "Please check the supplied feature "
                    "values and their data types. "
                    f"Details: {str(error)}"
                ),
            ) from error

        if len(predictions) == 0:
            raise HTTPException(
                status_code=500,
                detail=(
                    "The model returned no prediction."
                ),
            )

        prediction = normalize_prediction(
            predictions[0]
        )

        # --------------------------------------------------
        # Classification probabilities.
        # --------------------------------------------------

        probabilities = None
        classes = None

        if hasattr(
            model,
            "predict_proba",
        ):
            try:
                probability_values = (
                    model.predict_proba(
                        input_df
                    )[0]
                )

                probabilities = [
                    round(
                        float(value),
                        6,
                    )
                    for value in probability_values
                ]

                model_step = (
                    model.named_steps.get(
                        "model"
                    )
                    if hasattr(
                        model,
                        "named_steps",
                    )
                    else None
                )

                if (
                    model_step is not None
                    and hasattr(
                        model_step,
                        "classes_",
                    )
                ):
                    classes = [
                        normalize_prediction(
                            value
                        )
                        for value in (
                            model_step.classes_
                        )
                    ]

            except Exception:
                probabilities = None
                classes = None

        # --------------------------------------------------
        # Determine model name.
        # --------------------------------------------------

        model_step = (
            model.named_steps.get(
                "model"
            )
            if hasattr(
                model,
                "named_steps",
            )
            else None
        )

        model_name = (
            type(model_step).__name__
            if model_step is not None
            else type(model).__name__
        )

        # --------------------------------------------------
        # Return the original user-facing features rather
        # than only the engineered internal representation.
        # --------------------------------------------------

        return {
            "dataset_id": dataset_id,
            "dataset_name": dataset.name,
            "status": "completed",
            "model_id": request.model_id,
            "model_name": model_name,
            "prediction": prediction,
            "probabilities": probabilities,
            "classes": classes,
            "features_used": request.features,
            "model_features_used": expanded_features,
            "expected_model_columns": expected_columns,
        }

    finally:
        try:
            stack.close()
        finally:
            db.close()


# --------------------------------------------------
# What-If Prediction + SHAP Explanation
# --------------------------------------------------

@router.post("/{dataset_id}/ml/predict/explain")
def predict_with_explanation(
    dataset_id: int,
    request: MLPredictRequest,
    current_user: User = Depends(get_current_user),
):
    """
    Generate a What-If prediction together with a SHAP explanation.

    The request uses the same human-readable feature format as
    /ml/predict. AegisAI:
    1. Loads the selected dataset.
    2. Loads the trained model.
    3. Validates the supplied features.
    4. Expands date columns into the engineered features used by
       the model.
    5. Generates the prediction.
    6. Generates SHAP feature contributions for that What-If row.

    This endpoint is designed for the Model Lab What-If Simulator.
    """

    db = SessionLocal()
    stack = ExitStack()

    try:
        dataset = get_dataset_or_404(db, dataset_id, current_user.id)
        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        if not request.features:
            raise HTTPException(
                status_code=400,
                detail="At least one feature value is required.",
            )

        # --------------------------------------------------
        # Load the original dataset.
        # --------------------------------------------------

        try:
            original_df = load_dataset(
                source_path,
            )

        except Exception as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

        # --------------------------------------------------
        # Load the trained model.
        # --------------------------------------------------

        model_run = ensure_model_belongs_to_dataset(db, dataset_id, request.model_id)

        try:
            model = load_model(
                request.model_id,
                model_run.model_path,
                user_id=current_user.id,
                dataset_id=dataset_id,
            )

        except HTTPException:
            raise

        except FileNotFoundError as error:
            raise HTTPException(
                status_code=404,
                detail=str(error),
            ) from error

        except Exception as error:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Unable to load the saved model: "
                    f"{str(error)}"
                ),
            ) from error

        if not hasattr(model, "predict"):
            raise HTTPException(
                status_code=400,
                detail=(
                    "The saved model does not support "
                    "prediction."
                ),
            )

        expected_columns = get_expected_model_columns(
            model
        )

        # --------------------------------------------------
        # Validate supplied feature names.
        #
        # Accept:
        # 1. Original dataset columns.
        # 2. Already-engineered model columns.
        # --------------------------------------------------

        allowed_original_columns = {
            str(column)
            for column in original_df.columns
        }

        allowed_engineered_columns = set(
            expected_columns
        )

        unknown_features = [
            key
            for key in request.features
            if (
                key not in allowed_original_columns
                and key not in allowed_engineered_columns
            )
        ]

        if unknown_features:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": (
                        "One or more supplied features "
                        "do not exist in the dataset or "
                        "trained model."
                    ),
                    "unknown_features": unknown_features,
                },
            )

        # --------------------------------------------------
        # Expand normal date values into the exact engineered
        # date features used during model training.
        # --------------------------------------------------

        expanded_features = expand_date_features(
            request.features,
            expected_columns,
        )

        # --------------------------------------------------
        # Build the exact one-row dataframe expected by the
        # saved preprocessing pipeline.
        # --------------------------------------------------

        input_df = build_prediction_dataframe(
            expanded_features,
            expected_columns,
        )

        # --------------------------------------------------
        # Convert datetime values when an original dataset
        # column is actually datetime typed.
        # --------------------------------------------------

        for column in input_df.columns:
            if column not in original_df.columns:
                continue

            original_series = original_df[column]

            is_datetime = (
                str(original_series.dtype)
                == "datetime64[ns]"
                or "datetime"
                in str(
                    original_series.dtype
                ).lower()
            )

            if is_datetime:
                input_df[column] = pd.to_datetime(
                    input_df[column],
                    errors="coerce",
                )

        # --------------------------------------------------
        # Generate the prediction first.
        # --------------------------------------------------

        try:
            predictions = model.predict(
                input_df,
            )

        except Exception as error:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Prediction failed. "
                    "Please check the supplied feature "
                    "values and their data types. "
                    f"Details: {str(error)}"
                ),
            ) from error

        if len(predictions) == 0:
            raise HTTPException(
                status_code=500,
                detail=(
                    "The model returned no prediction."
                ),
            )

        prediction = normalize_prediction(
            predictions[0]
        )

        # --------------------------------------------------
        # Determine the model name.
        # --------------------------------------------------

        model_step = (
            model.named_steps.get("model")
            if hasattr(
                model,
                "named_steps",
            )
            else None
        )

        model_name = (
            type(model_step).__name__
            if model_step is not None
            else type(model).__name__
        )

        # --------------------------------------------------
        # Reuse the authorized, already loaded pipeline for SHAP.
        # --------------------------------------------------

        # --------------------------------------------------
        # Generate SHAP explanation for the What-If row.
        # --------------------------------------------------

        try:
            explanation = explain_dataframe(
                model_path=model_run.model_path,
                input_df=input_df,
                background_df=original_df,
                top_n=10,
                model_pipeline=model,
            )

        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail=(
                    "SHAP explanation could not be generated. "
                    f"Details: {str(error)}"
                ),
            ) from error

        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=(
                    "SHAP explanation failed. "
                    f"Details: {str(error)}"
                ),
            ) from error

        # --------------------------------------------------
        # Return both prediction and explanation.
        # --------------------------------------------------

        return {
            "dataset_id": dataset_id,
            "dataset_name": dataset.name,
            "status": "completed",
            "model_id": request.model_id,
            "model_name": model_name,
            "prediction": prediction,
            "features_used": request.features,
            "model_features_used": expanded_features,
            "expected_model_columns": expected_columns,
            "explanation": explanation,
        }

    finally:
        try:
            stack.close()
        finally:
            db.close()

# --------------------------------------------------
# Individual Dataset Row SHAP Explanation
# --------------------------------------------------

@router.get("/{dataset_id}/ml/shap")
def explain_dataset_row(
    dataset_id: int,
    model_id: str,
    row_index: int = 0,
    top_n: int = 10,
    current_user: User = Depends(get_current_user),
):
    """Generate a SHAP explanation for one original dataset row."""
    db = SessionLocal()
    stack = ExitStack()

    try:
        dataset = get_dataset_or_404(db, dataset_id, current_user.id)
        source_path = stack.enter_context(
            local_dataset_path(dataset.file_path, current_user.id)
        )

        if row_index < 0:
            raise HTTPException(
                status_code=400,
                detail="Row index cannot be negative.",
            )

        if not model_id.strip():
            raise HTTPException(
                status_code=400,
                detail="model_id is required.",
            )

        # Ensure the selected model belongs to this dataset.
        model_run = (
            db.query(ModelRun)
            .filter(
                ModelRun.dataset_id == dataset_id,
                ModelRun.model_id == model_id,
            )
            .first()
        )

        if model_run is None:
            raise HTTPException(
                status_code=404,
                detail="Trained model not found for this dataset.",
            )

        try:
            model = load_model(
                model_id,
                model_run.model_path,
                user_id=current_user.id,
                dataset_id=dataset_id,
            )
            explanation = explain_model(
                file_path=source_path,
                model_id=model_id,
                row_index=row_index,
                top_n=max(1, min(top_n, 50)),
                model_pipeline=model,
            )
        except HTTPException:
            raise
        except FileNotFoundError as error:
            raise HTTPException(
                status_code=404,
                detail=str(error),
            ) from error
        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error
        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=(
                    "SHAP explanation failed. "
                    f"Details: {str(error)}"
                ),
            ) from error

        return {
            "dataset_id": dataset_id,
            "dataset_name": dataset.name,
            "status": "completed",
            "model_id": model_id,
            "row_index": row_index,
            **explanation,
        }

    finally:
        try:
            stack.close()
        finally:
            db.close()
