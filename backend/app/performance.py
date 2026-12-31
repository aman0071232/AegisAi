from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models import Dataset, ModelRun, User
from app.auth import get_current_user
from app.dataset_storage import local_dataset_path
from app.ml_engine import (
    load_dataset,
    load_model,
    prepare_features,
    detect_target_type,
)


router = APIRouter(
    prefix="/datasets",
    tags=["Model Performance"],
)


# ============================================================
# HELPERS
# ============================================================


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


def get_model_run_or_404(
    db: Session,
    dataset_id: int,
    model_id: str,
) -> ModelRun:
    model_run = (
        db.query(ModelRun)
        .filter(
            ModelRun.dataset_id == dataset_id,
            ModelRun.model_id == model_id,
        )
        .first()
    )

    if not model_run:
        raise HTTPException(
            status_code=404,
            detail="Saved model was not found for this dataset.",
        )

    return model_run


def safe_float(
    value: Any,
    digits: int = 6,
) -> float | None:
    try:
        number = float(value)

        if not math.isfinite(number):
            return None

        return round(number, digits)

    except (
        TypeError,
        ValueError,
    ):
        return None


def safe_value(
    value: Any,
) -> Any:
    """
    Convert NumPy / pandas values into JSON-safe values.
    """

    if value is None:
        return None

    if pd.isna(value):
        return None

    if isinstance(
        value,
        (
            np.integer,
            np.floating,
            np.bool_,
        ),
    ):
        value = value.item()

    if isinstance(value, float):
        if not math.isfinite(value):
            return None

        return round(value, 6)

    if isinstance(value, (
        int,
        bool,
        str,
    )):
        return value

    return str(value)


def safe_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    problem_type: str,
    test_size: float,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    """
    Reproduce the deterministic split used by the ML engine.

    The model engine uses random_state=42 and stratification
    when classification data allows it.
    """

    stratify = None

    if problem_type == "classification":
        value_counts = y.value_counts()

        if (
            len(value_counts) > 1
            and value_counts.min() >= 2
        ):
            stratify = y

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=stratify,
    )


def normalize_metric_map(
    metrics: dict[str, Any],
) -> dict[str, Any]:
    normalized = {}

    for key, value in metrics.items():
        if isinstance(
            value,
            (
                int,
                float,
                np.integer,
                np.floating,
            ),
        ):
            normalized[key] = safe_float(value)
        else:
            normalized[key] = safe_value(value)

    return normalized


def build_regression_error_records(
    y_true: pd.Series,
    predictions: np.ndarray,
    original_indices: list[Any],
    max_records: int = 25,
) -> list[dict[str, Any]]:
    records = []

    for position, (
        actual,
        predicted,
        original_index,
    ) in enumerate(
        zip(
            y_true.tolist(),
            predictions.tolist(),
            original_indices,
        )
    ):
        actual_value = safe_float(actual)
        predicted_value = safe_float(predicted)

        if (
            actual_value is None
            or predicted_value is None
        ):
            continue

        error = predicted_value - actual_value
        absolute_error = abs(error)

        records.append(
            {
                "test_position": position,
                "record_index": safe_value(
                    original_index
                ),
                "actual": actual_value,
                "predicted": predicted_value,
                "error": safe_float(error),
                "absolute_error": safe_float(
                    absolute_error
                ),
                "direction": (
                    "over_prediction"
                    if error > 0
                    else "under_prediction"
                    if error < 0
                    else "exact"
                ),
            }
        )

    records.sort(
        key=lambda item: (
            item["absolute_error"] is not None,
            item["absolute_error"] or 0,
        ),
        reverse=True,
    )

    return records[:max_records]
def build_regression_error_analysis(
    y_true: pd.Series,
    predictions: np.ndarray,
    original_indices: list[Any],
    limit: int = 8,
) -> dict[str, Any]:
    """
    Build extended regression error analytics from the
    complete held-out test predictions.
    """

    records = build_regression_error_records(
        y_true,
        predictions,
        original_indices,
        max_records=len(y_true),
    )

    if not records:
        return {
            "total_records": 0,
            "mape": None,
            "best_predictions": [],
            "worst_predictions": [],
            "error_distribution": [],
            "outlier_threshold": None,
            "outlier_count": 0,
            "outliers": [],
        }

    # Best and worst predictions
    best_predictions = sorted(
        records,
        key=lambda item: item["absolute_error"],
    )[:limit]

    worst_predictions = records[:limit]

    # Absolute errors across the complete test set
    absolute_errors = np.array(
        [item["absolute_error"] for item in records],
        dtype=float,
    )

    # MAPE: exclude actual values equal to zero
    actual_values = np.asarray(
        y_true,
        dtype=float,
    )
    prediction_values = np.asarray(
        predictions,
        dtype=float,
    )

    non_zero_mask = actual_values != 0

    percentage_errors = (
        np.abs(
            (
                prediction_values[non_zero_mask]
                - actual_values[non_zero_mask]
            )
            / actual_values[non_zero_mask]
        )
        * 100
    )

    mape = (
        safe_float(np.mean(percentage_errors))
        if len(percentage_errors) > 0
        else None
    )

    # Error distribution
    if len(absolute_errors) == 1 or np.all(
        absolute_errors == absolute_errors[0]
    ):
        error_distribution = [
            {
                "bin_start": safe_float(
                    absolute_errors[0]
                ),
                "bin_end": safe_float(
                    absolute_errors[0]
                ),
                "count": int(len(absolute_errors)),
            }
        ]
    else:
        counts, edges = np.histogram(
            absolute_errors,
            bins=min(10, len(absolute_errors)),
        )

        error_distribution = [
            {
                "bin_start": safe_float(edges[index]),
                "bin_end": safe_float(edges[index + 1]),
                "count": int(count),
            }
            for index, count in enumerate(counts)
        ]

    # High-error outliers using the 1.5 × IQR rule
    q1 = float(np.percentile(absolute_errors, 25))
    q3 = float(np.percentile(absolute_errors, 75))
    iqr = q3 - q1

    outlier_threshold = q3 + (1.5 * iqr)

    outliers = [
        item
        for item in records
        if item["absolute_error"] > outlier_threshold
    ]

    return {
        "total_records": len(records),
        "mape": mape,
        "best_predictions": best_predictions,
        "worst_predictions": worst_predictions,
        "error_distribution": error_distribution,
        "outlier_threshold": safe_float(
            outlier_threshold
        ),
        "outlier_count": len(outliers),
        "outliers": outliers[:limit],
    }

def build_classification_records(
    y_true: pd.Series,
    predictions: np.ndarray,
    original_indices: list[Any],
    max_records: int = 25,
) -> list[dict[str, Any]]:
    records = []

    for position, (
        actual,
        predicted,
        original_index,
    ) in enumerate(
        zip(
            y_true.tolist(),
            predictions.tolist(),
            original_indices,
        )
    ):
        actual_value = safe_value(actual)
        predicted_value = safe_value(predicted)

        records.append(
            {
                "test_position": position,
                "record_index": safe_value(
                    original_index
                ),
                "actual": actual_value,
                "predicted": predicted_value,
                "correct": (
                    actual_value == predicted_value
                ),
            }
        )

    incorrect = [
        item
        for item in records
        if not item["correct"]
    ]

    correct = [
        item
        for item in records
        if item["correct"]
    ]

    return (
        incorrect[:max_records]
        + correct[
            : max(0, max_records - len(incorrect))
        ]
    )


def build_feature_importance(
    model_run: ModelRun,
    limit: int = 15,
) -> list[dict[str, Any]]:
    raw = model_run.feature_importance

    if not isinstance(raw, list):
        return []

    cleaned = []

    for item in raw:
        if not isinstance(item, dict):
            continue

        feature = (
            item.get("feature")
            or item.get("name")
        )

        importance = item.get(
            "importance"
        )

        if not feature:
            continue

        numeric_importance = safe_float(
            importance
        )

        if numeric_importance is None:
            continue

        cleaned.append(
            {
                "feature": str(feature),
                "importance": numeric_importance,
            }
        )

    cleaned.sort(
        key=lambda item: item["importance"],
        reverse=True,
    )

    return cleaned[:limit]


def build_prediction_distribution(
    predictions: np.ndarray,
    bins: int = 12,
) -> list[dict[str, Any]]:
    values = pd.to_numeric(
        pd.Series(predictions),
        errors="coerce",
    ).dropna()

    if values.empty:
        return []

    if values.nunique() <= 1:
        value = safe_float(
            values.iloc[0]
        )

        return [
            {
                "bin": (
                    str(value)
                    if value is not None
                    else "unknown"
                ),
                "count": int(len(values)),
            }
        ]

    actual_bins = min(
        bins,
        max(2, int(values.nunique())),
    )

    counts, edges = np.histogram(
        values.to_numpy(dtype=float),
        bins=actual_bins,
    )

    distribution = []

    for index, count in enumerate(counts):
        lower = edges[index]
        upper = edges[index + 1]

        distribution.append(
            {
                "bin_start": safe_float(
                    lower
                ),
                "bin_end": safe_float(
                    upper
                ),
                "count": int(count),
            }
        )

    return distribution


def build_actual_predicted_points(
    y_true: pd.Series,
    predictions: np.ndarray,
    limit: int = 150,
) -> list[dict[str, Any]]:
    points = []

    for actual, predicted in zip(
        y_true.tolist(),
        predictions.tolist(),
    ):
        actual_value = safe_float(actual)
        predicted_value = safe_float(predicted)

        if (
            actual_value is None
            or predicted_value is None
        ):
            continue

        points.append(
            {
                "actual": actual_value,
                "predicted": predicted_value,
            }
        )

        if len(points) >= limit:
            break

    return points


def build_confusion_matrix(
    y_true: pd.Series,
    predictions: np.ndarray,
) -> dict[str, Any]:
    labels = sorted(
        {
            str(value)
            for value in y_true.tolist()
            + predictions.tolist()
        }
    )

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=labels,
    )

    return {
        "labels": labels,
        "matrix": matrix.tolist(),
    }


# ============================================================
# MAIN PERFORMANCE ENDPOINT
# ============================================================


@router.get(
    "/{dataset_id}/ml/performance"
)
def get_model_performance(
    dataset_id: int,
    model_id: str | None = None,
    current_user: User = Depends(get_current_user),
):
    """
    Evaluate a saved model on the same deterministic held-out
    test split used during model training.

    This endpoint intentionally does not retrain the model.

    It loads:
        dataset
        saved ModelRun metadata
        saved joblib pipeline

    Then:
        1. prepares the dataset
        2. reproduces the random_state=42 split
        3. runs predictions
        4. calculates verified metrics
        5. builds prediction/error analytics
    """

    db = SessionLocal()

    try:
        dataset = get_dataset_or_404(
            db,
            dataset_id,
            current_user.id,
        )

        # ----------------------------------------------------
        # Select model
        # ----------------------------------------------------

        if model_id:
            model_run = get_model_run_or_404(
                db,
                dataset_id,
                model_id,
            )
        else:
            model_run = (
                db.query(ModelRun)
                .filter(
                    ModelRun.dataset_id
                    == dataset_id
                )
                .order_by(
                    ModelRun.created_at.desc()
                )
                .first()
            )

            if not model_run:
                raise HTTPException(
                    status_code=404,
                    detail=(
                        "No trained models are "
                        "available for this dataset."
                    ),
                )

        # ----------------------------------------------------
        # Load dataset
        # ----------------------------------------------------

        try:
            with local_dataset_path(dataset.file_path, current_user.id) as source_path:
                df = load_dataset(source_path)
        except HTTPException:
            raise
        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Unable to load the dataset "
                    f"for performance evaluation: {error}"
                ),
            ) from error

        # ----------------------------------------------------
        # Prepare features exactly like ML engine
        # ----------------------------------------------------

        try:
            (
                X,
                y,
                numeric_columns,
                categorical_columns,
                feature_audit_from_engine,
            ) = prepare_features(
                df,
                model_run.target_column,
            )
        except Exception as error:
            raise HTTPException(
                status_code=422,
                detail=(
                    "The dataset could not be prepared "
                    f"for performance evaluation: {error}"
                ),
            ) from error

        # ----------------------------------------------------
        # Remove rows with missing target
        # ----------------------------------------------------

        valid_target = ~y.isna()

        X = X.loc[
            valid_target
        ].copy()

        y = y.loc[
            valid_target
        ].copy()

        if len(X) < 20:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Not enough usable rows remain "
                    "after removing missing target values."
                ),
            )

        # ----------------------------------------------------
        # Determine problem type
        # ----------------------------------------------------

        problem_type = detect_target_type(
            y
        )

        # ----------------------------------------------------
        # Reproduce deterministic split
        # ----------------------------------------------------

        expected_test_rows = (
            model_run.testing_rows
        )

        if model_run.training_rows > 0:
            expected_total_rows = (
                model_run.training_rows
                + model_run.testing_rows
            )

            if (
                expected_total_rows == len(X)
            ):
                test_size = (
                    model_run.testing_rows
                    / expected_total_rows
                )
            else:
                test_size = (
                    model_run.testing_rows
                    / max(
                        1,
                        model_run.training_rows
                        + model_run.testing_rows,
                    )
                )
        else:
            test_size = 0.2

        test_size = min(
            0.4,
            max(
                0.1,
                float(test_size),
            ),
        )

        try:
            (
                X_train,
                X_test,
                y_train,
                y_test,
            ) = safe_train_test_split(
                X,
                y,
                problem_type,
                test_size,
            )
        except Exception as error:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Unable to reproduce the model "
                    f"test split: {error}"
                ),
            ) from error

        # ----------------------------------------------------
        # Load saved model
        # ----------------------------------------------------

        try:
            model = load_model(
                model_run.model_id,
                model_run.model_path,
                user_id=current_user.id,
                dataset_id=dataset_id,
            )
        except HTTPException:
            raise
        except Exception as error:
            raise HTTPException(
                status_code=404,
                detail=(
                    "The saved model artifact "
                    f"could not be loaded: {error}"
                ),
            ) from error

        # ----------------------------------------------------
        # Generate predictions
        # ----------------------------------------------------

        try:
            predictions = model.predict(
                X_test
            )
        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=(
                    "The saved model could not "
                    f"generate predictions: {error}"
                ),
            ) from error

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        metrics: dict[str, Any]

        if problem_type == "classification":
            accuracy = accuracy_score(
                y_test,
                predictions,
            )

            precision = precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )

            recall = recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )

            f1 = f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )

            metrics = {
                "accuracy": safe_float(
                    accuracy,
                    4,
                ),
                "precision": safe_float(
                    precision,
                    4,
                ),
                "recall": safe_float(
                    recall,
                    4,
                ),
                "f1_score": safe_float(
                    f1,
                    4,
                ),
                "roc_auc": None,
            }

            try:
                probabilities = (
                    model.predict_proba(
                        X_test
                    )
                )

                if (
                    probabilities.shape[1]
                    == 2
                ):
                    auc = roc_auc_score(
                        y_test,
                        probabilities[:, 1],
                    )

                    metrics["roc_auc"] = safe_float(
                        auc,
                        4,
                    )

            except Exception:
                metrics["roc_auc"] = None

        else:
            mae = mean_absolute_error(
                y_test,
                predictions,
            )

            rmse = np.sqrt(
                mean_squared_error(
                    y_test,
                    predictions,
                )
            )

            r2 = r2_score(
                y_test,
                predictions,
            )

            metrics = {
                "mae": safe_float(
                    mae,
                    4,
                ),
                "rmse": safe_float(
                    rmse,
                    4,
                ),
                "r2_score": safe_float(
                    r2,
                    4,
                ),
            }

        # ----------------------------------------------------
        # Error analysis
        # ----------------------------------------------------

        original_indices = list(
            X_test.index
        )
        error_analysis = None
        if problem_type == "regression":
            error_records = (
                build_regression_error_records(
                    y_test,
                    predictions,
                    original_indices,
                )
            )

            error_analysis = build_regression_error_analysis(
                y_test,
                predictions,
                original_indices,
            )

            actual_predicted = (
                build_actual_predicted_points(
                    y_test,
                    predictions,
                )
            )

            prediction_distribution = (
                build_prediction_distribution(
                    predictions
                )
            )

            classification_analysis = None
            confusion = None

        else:
            error_records = (
                build_classification_records(
                    y_test,
                    predictions,
                    original_indices,
                )
            )

            actual_predicted = []

            prediction_distribution = [
                {
                    "class": safe_value(
                        value
                    ),
                    "count": int(
                        np.sum(
                            predictions
                            == value
                        )
                    ),
                }
                for value in pd.unique(
                    predictions
                )
            ]

            confusion = (
                build_confusion_matrix(
                    y_test,
                    predictions,
                )
            )

            classification_analysis = {
                "correct_predictions": int(
                    np.sum(
                        predictions
                        == y_test.to_numpy()
                    )
                ),
                "incorrect_predictions": int(
                    np.sum(
                        predictions
                        != y_test.to_numpy()
                    ),
                ),
                "total_predictions": int(
                    len(y_test)
                ),
            }

        # ----------------------------------------------------
        # Residual statistics
        # ----------------------------------------------------

        residual_summary = None

        if problem_type == "regression":
            actual_array = np.asarray(
                y_test,
                dtype=float,
            )

            prediction_array = np.asarray(
                predictions,
                dtype=float,
            )

            residuals = (
                prediction_array
                - actual_array
            )

            residual_summary = {
                "mean_error": safe_float(
                    np.mean(residuals)
                ),
                "median_error": safe_float(
                    np.median(residuals)
                ),
                "mean_absolute_error": safe_float(
                    np.mean(
                        np.abs(residuals)
                    )
                ),
                "minimum_error": safe_float(
                    np.min(residuals)
                ),
                "maximum_error": safe_float(
                    np.max(residuals)
                ),
            }

        # ----------------------------------------------------
        # Feature importance
        # ----------------------------------------------------

        feature_importance = (
            build_feature_importance(
                model_run,
                limit=15,
            )
        )

        # ----------------------------------------------------
        # Feature metadata
        # ----------------------------------------------------

        usable_features = (
            numeric_columns
            + categorical_columns
        )

        feature_audit = (
            model_run.feature_audit
            if isinstance(
                model_run.feature_audit,
                dict,
            )
            else {}
        )

        # ----------------------------------------------------
        # Return verified result
        # ----------------------------------------------------

        return {
            "dataset_id": dataset_id,
            "dataset_name": dataset.name,
            "status": "available",
            "performance_version": "1.0",

            "model": {
                "model_id": model_run.model_id,
                "model_name": model_run.model_name,
                "problem_type": problem_type,
                "target_column": model_run.target_column,
                "trained_at": (
                    model_run.created_at.isoformat()
                    if model_run.created_at
                    else None
                ),
            },

            "evaluation": {
                "method": (
                    "deterministic held-out "
                    "test split"
                ),
                "random_state": 42,
                "training_rows": int(
                    len(X_train)
                ),
                "testing_rows": int(
                    len(X_test)
                ),
                "stored_training_rows": int(
                    model_run.training_rows
                ),
                "stored_testing_rows": int(
                    expected_test_rows
                ),
            },

            "metrics": normalize_metric_map(
                metrics
            ),

            "prediction_analysis": {
                "actual_vs_predicted": (
                    actual_predicted
                ),
                "prediction_distribution": (
                    prediction_distribution
                ),
                "error_records": (
                    error_records
                ),
                "error_analysis": error_analysis,
                "residual_summary": (
                    residual_summary
                ),
                "classification": (
                    classification_analysis
                ),
                "confusion_matrix": confusion,
            },

            "feature_importance": (
                feature_importance
            ),

            "features": {
                "usable_features": (
                    usable_features
                ),
                "numeric_features": (
                    numeric_columns
                ),
                "categorical_features": (
                    categorical_columns
                ),
                "audit": feature_audit,
            },

            "notes": [
                (
                    "Metrics are calculated from the "
                    "saved model's predictions on a "
                    "deterministic held-out test split."
                ),
                (
                    "The saved model artifact is loaded "
                    "without retraining."
                ),
                (
                    "The split uses random_state=42 "
                    "to reproduce the training workflow."
                ),
                (
                    "This evaluation is based on the "
                    "available dataset and does not "
                    "represent live production traffic."
                ),
            ],
        }

    finally:
        db.close()
