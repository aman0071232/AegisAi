from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models import Dataset, ModelRun
from app.ml_engine import (
    load_dataset,
    load_model,
    train_models,
)
from app.shap_engine import explain_dataframe, explain_model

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
) -> Dataset:
    dataset = (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id)
        .first()
    )

    if not dataset:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found.",
        )

    return dataset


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


@router.get("/{dataset_id}/ml/info")
def get_ml_info(
    dataset_id: int,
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

    try:
        dataset = get_dataset_or_404(
            db,
            dataset_id,
        )

        try:
            df = load_dataset(
                dataset.file_path,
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
            unique_count = item[
                "unique_values"
            ]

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
        db.close()


@router.post("/{dataset_id}/ml/train")
def train_ml_models(
    dataset_id: int,
    request: MLTrainRequest,
):
    """
    Train and compare multiple ML models for the
    selected target column.
    """

    db = SessionLocal()

    try:
        dataset = get_dataset_or_404(
            db,
            dataset_id,
        )

        try:
            result = train_models(
                file_path=dataset.file_path,
                target_column=request.target_column,
                test_size=request.test_size,
            )

        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

        except FileNotFoundError as error:
            raise HTTPException(
                status_code=404,
                detail=str(error),
            ) from error

        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Model training failed: "
                    f"{str(error)}"
                ),
            ) from error

        # --------------------------------------------------
        # Persist every trained model in PostgreSQL.
        # The actual sklearn pipeline remains in backend/models.
        # --------------------------------------------------

        model_records = []

        for trained_model in result.get("models", []):
            model_id = str(trained_model.get("model_id", "")).strip()

            if not model_id:
                continue

            model_path = (
                Path(__file__).resolve().parent.parent
                / "models"
                / f"{model_id}.joblib"
            )

            record = ModelRun(
                dataset_id=dataset_id,
                model_id=model_id,
                model_name=str(
                    trained_model.get("model_name", model_id)
                ),
                problem_type=str(
                    result.get("problem_type", "unknown")
                ),
                target_column=str(
                    result.get("target_column", request.target_column)
                ),
                metrics=trained_model.get("metrics", {}),
                feature_importance=trained_model.get(
                    "feature_importance", []
                ),
                feature_audit=result.get(
                    "feature_audit", {}
                ),
                model_path=str(model_path),
                training_rows=int(
                    result.get("training_rows", 0)
                ),
                testing_rows=int(
                    result.get("testing_rows", 0)
                ),
            )

            db.add(record)
            model_records.append(model_id)

        try:
            db.commit()
        except Exception as error:
            db.rollback()
            raise HTTPException(
                status_code=500,
                detail=(
                    "Models were trained successfully, but "
                    "training history could not be saved: "
                    f"{str(error)}"
                ),
            ) from error

        return {
            "dataset_id": dataset_id,
            "dataset_name": dataset.name,
            "status": "completed",
            "history_saved": len(model_records),
            **result,
        }

    finally:
        db.close()


@router.get("/{dataset_id}/ml/history")
def get_model_history(
    dataset_id: int,
):
    """
    Return model-training history stored in PostgreSQL for a dataset.

    Results are ordered newest-first and include the searchable
    training metadata required by the Model Lab / Model Registry UI.
    """

    db = SessionLocal()

    try:
        dataset = get_dataset_or_404(
            db,
            dataset_id,
        )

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

    try:
        dataset = get_dataset_or_404(
            db,
            dataset_id,
        )

        try:
            original_df = load_dataset(
                dataset.file_path,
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

        try:
            model = load_model(
                request.model_id,
            )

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
        db.close()


# --------------------------------------------------
# What-If Prediction + SHAP Explanation
# --------------------------------------------------

@router.post("/{dataset_id}/ml/predict/explain")
def predict_with_explanation(
    dataset_id: int,
    request: MLPredictRequest,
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

    try:
        dataset = get_dataset_or_404(
            db,
            dataset_id,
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
                dataset.file_path,
            )

        except Exception as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

        # --------------------------------------------------
        # Load the trained model.
        # --------------------------------------------------

        try:
            model = load_model(
                request.model_id,
            )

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
        # Locate the saved pipeline so the SHAP engine can
        # load the exact same trained model.
        # --------------------------------------------------

        model_path = (
            Path(__file__).resolve().parent.parent
            / "models"
            / f"{request.model_id}.joblib"
        )

        if not model_path.exists():
            raise HTTPException(
                status_code=404,
                detail=(
                    "Saved model file was not found: "
                    f"{request.model_id}.joblib"
                ),
            )

        # --------------------------------------------------
        # Generate SHAP explanation for the What-If row.
        # --------------------------------------------------

        try:
            explanation = explain_dataframe(
                model_path=str(model_path),
                input_df=input_df,
                background_df=original_df,
                top_n=10,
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
):
    """Generate a SHAP explanation for one original dataset row."""
    db = SessionLocal()

    try:
        dataset = get_dataset_or_404(db, dataset_id)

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
            explanation = explain_model(
                file_path=dataset.file_path,
                model_id=model_id,
                row_index=row_index,
                top_n=max(1, min(top_n, 50)),
            )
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
        db.close()
