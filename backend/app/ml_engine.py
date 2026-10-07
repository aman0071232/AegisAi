from __future__ import annotations

import os
import re
import uuid
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True,
)


# ============================================================
# DATA LOADING
# ============================================================


def load_dataset(
    file_path: str,
) -> pd.DataFrame:
    """
    Load a CSV or Excel dataset.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    extension = os.path.splitext(
        file_path
    )[1].lower()

    if extension == ".csv":
        return pd.read_csv(file_path)

    if extension in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)

    raise ValueError(
        "Unsupported dataset format. "
        "Only CSV and Excel files are supported."
    )


# ============================================================
# TARGET DETECTION
# ============================================================


def detect_target_type(
    series: pd.Series,
) -> str:
    """
    Determine whether the target should be treated as
    classification or regression.

    Rules:
    - Boolean/category/object/string -> classification
    - Numeric with <= 20 unique values -> classification
    - Numeric with > 20 unique values -> regression
    """
    clean = series.dropna()

    if clean.empty:
        raise ValueError(
            "Target column contains no usable values."
        )

    if (
        pd.api.types.is_bool_dtype(clean)
        or pd.api.types.is_object_dtype(clean)
        or pd.api.types.is_string_dtype(clean)
        or pd.api.types.is_categorical_dtype(clean)
    ):
        return "classification"

    if pd.api.types.is_numeric_dtype(clean):
        unique_count = clean.nunique()

        if unique_count <= 20:
            return "classification"

        return "regression"

    return "classification"


# ============================================================
# FEATURE AUDIT HELPERS
# ============================================================


def _normalized_name(
    value: str,
) -> str:
    """
    Normalize a column name for comparisons.
    """
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).lower(),
    ).strip("_")


def is_identifier_like_column(
    series: pd.Series,
) -> bool:
    """
    Detect identifier-like columns that should generally not
    be used as predictive features.

    Examples:
    - Order_ID
    - Customer_ID
    - Transaction_ID
    - UUID
    """
    name = str(series.name)
    normalized = _normalized_name(name)

    if any(
        token in normalized.split("_")
        for token in {
            "id",
            "uuid",
            "identifier",
        }
    ):
        return True

    if len(series) == 0:
        return False

    unique_ratio = (
        series.nunique(dropna=True)
        / max(len(series), 1)
    )

    return (
        unique_ratio >= 0.98
        and not pd.api.types.is_numeric_dtype(
            series
        )
    )


def is_date_like_column(
    series: pd.Series,
) -> bool:
    """
    Detect date/time columns using both the column name
    and the actual values.
    """
    name = _normalized_name(
        str(series.name)
    )

    date_name_tokens = {
        "date",
        "time",
        "timestamp",
        "datetime",
    }

    if any(
        token in name.split("_")
        for token in date_name_tokens
    ):
        return True

    if pd.api.types.is_datetime64_any_dtype(
        series
    ):
        return True

    clean = series.dropna()

    if len(clean) < 5:
        return False

    if pd.api.types.is_numeric_dtype(clean):
        return False

    try:
        parsed = pd.to_datetime(
            clean,
            errors="coerce",
        )

        valid_ratio = (
            parsed.notna().sum()
            / len(clean)
        )

        return valid_ratio >= 0.8

    except Exception:
        return False


def contains_target_reference(
    feature_name: str,
    target_column: str,
) -> bool:
    """
    Detect possible target leakage based on the target name.

    Example:
        target = Profit
        feature = Profit_Margin

    This is a warning heuristic, not proof of leakage.
    """
    target_normalized = _normalized_name(
        target_column
    )

    feature_normalized = _normalized_name(
        feature_name
    )

    if not target_normalized:
        return False

    target_tokens = [
        token
        for token in target_normalized.split("_")
        if len(token) >= 3
    ]

    feature_tokens = set(
        feature_normalized.split("_")
    )

    return any(
        token in feature_tokens
        for token in target_tokens
    )


# ============================================================
# DATE FEATURE ENGINEERING
# ============================================================


def expand_date_columns(
    df: pd.DataFrame,
    date_columns: list[str],
) -> pd.DataFrame:
    """
    Convert date columns into calendar features.

    Original date columns are removed and replaced with:
    - year
    - month
    - day
    - day_of_week
    - quarter
    """
    working = df.copy()

    for column in date_columns:
        if column not in working.columns:
            continue

        parsed = pd.to_datetime(
            working[column],
            errors="coerce",
        )

        working = working.drop(
            columns=[column]
        )

        working[
            f"{column}__year"
        ] = parsed.dt.year

        working[
            f"{column}__month"
        ] = parsed.dt.month

        working[
            f"{column}__day"
        ] = parsed.dt.day

        working[
            f"{column}__day_of_week"
        ] = parsed.dt.dayofweek

        working[
            f"{column}__quarter"
        ] = parsed.dt.quarter

    return working


# ============================================================
# FEATURE AUDIT
# ============================================================


def audit_features(
    df: pd.DataFrame,
    target_column: str,
) -> dict[str, Any]:
    """
    Audit dataset features before model training.

    The audit identifies:
    - identifier-like columns
    - date columns
    - possible target leakage
    - empty columns
    - usable features

    IMPORTANT:
    Potential target leakage columns are excluded from
    training. They remain visible in the audit so the user
    knows why they were excluded.
    """
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist."
        )

    features: list[dict[str, Any]] = []

    usable_features: list[str] = []
    excluded_features: list[str] = []
    identifier_columns: list[str] = []
    date_columns: list[str] = []
    potential_leakage_columns: list[str] = []

    for column in df.columns:
        if column == target_column:
            continue

        series = df[column]

        missing = int(
            series.isna().sum()
        )

        unique_values = int(
            series.nunique(
                dropna=True
            )
        )

        unique_ratio = round(
            (
                unique_values
                / len(df)
                if len(df)
                else 0
            ),
            4,
        )

        # Completely empty columns.
        if series.isna().all():
            excluded_features.append(
                str(column)
            )

            features.append(
                {
                    "name": str(column),
                    "type": "empty",
                    "status": "excluded",
                    "reason": (
                        "Column contains no usable values."
                    ),
                    "missing": missing,
                    "unique_values": unique_values,
                    "unique_ratio": unique_ratio,
                    "potential_target_leakage": False,
                }
            )

            continue

        # Identifier detection.
        if is_identifier_like_column(
            series
        ):
            identifier_columns.append(
                str(column)
            )

            excluded_features.append(
                str(column)
            )

            features.append(
                {
                    "name": str(column),
                    "type": "identifier",
                    "status": "excluded",
                    "reason": (
                        "Identifier-like column can create "
                        "memorization or high-cardinality noise."
                    ),
                    "missing": missing,
                    "unique_values": unique_values,
                    "unique_ratio": unique_ratio,
                    "potential_target_leakage": False,
                }
            )

            continue

        # Date detection.
        if is_date_like_column(
            series
        ):
            date_columns.append(
                str(column)
            )

            features.append(
                {
                    "name": str(column),
                    "type": "date",
                    "status": "transformed",
                    "reason": (
                        "Date column will be converted into "
                        "calendar features."
                    ),
                    "missing": missing,
                    "unique_values": unique_values,
                    "unique_ratio": unique_ratio,
                    "potential_target_leakage": False,
                }
            )

            usable_features.append(
                str(column)
            )

            continue

        # Potential target leakage.
        possible_leakage = (
            contains_target_reference(
                str(column),
                target_column,
            )
        )

        if possible_leakage:
            potential_leakage_columns.append(
                str(column)
            )

            excluded_features.append(
                str(column)
            )

            features.append(
                {
                    "name": str(column),
                    "type": (
                        "numeric"
                        if pd.api.types.is_numeric_dtype(
                            series
                        )
                        else "categorical"
                    ),
                    "status": "excluded",
                    "reason": (
                        "Feature name references the target. "
                        "Potential target leakage detected, so "
                        "the feature is excluded from training."
                    ),
                    "missing": missing,
                    "unique_values": unique_values,
                    "unique_ratio": unique_ratio,
                    "potential_target_leakage": True,
                }
            )

            continue

        # Normal feature.
        if pd.api.types.is_numeric_dtype(
            series
        ) or pd.api.types.is_bool_dtype(
            series
        ):
            feature_type = "numeric"
        else:
            feature_type = "categorical"

        usable_features.append(
            str(column)
        )

        features.append(
            {
                "name": str(column),
                "type": feature_type,
                "status": "usable",
                "reason": (
                    "Suitable for model training."
                ),
                "missing": missing,
                "unique_values": unique_values,
                "unique_ratio": unique_ratio,
                "potential_target_leakage": False,
            }
        )

    return {
        "target_column": target_column,
        "features": features,
        "usable_features": usable_features,
        "excluded_features": excluded_features,
        "identifier_columns": identifier_columns,
        "date_columns": date_columns,
        "potential_leakage_columns": (
            potential_leakage_columns
        ),
    }


# ============================================================
# FEATURE PREPARATION
# ============================================================


def prepare_features(
    df: pd.DataFrame,
    target_column: str,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    list[str],
    list[str],
    dict[str, Any],
]:
    """
    Prepare features for model training.

    Returns:
        X
        y
        numeric_columns
        categorical_columns
        feature_audit
    """
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist."
        )

    working = df.copy()

    # Remove completely empty rows.
    working = working.dropna(
        how="all"
    )

    if working.empty:
        raise ValueError(
            "Dataset contains no usable rows."
        )

    # Audit before feature transformation.
    audit = audit_features(
        working,
        target_column,
    )

    y = working[
        target_column
    ].copy()

    # Only keep features that passed the audit.
    selected_columns = audit[
        "usable_features"
    ].copy()

    X = working[
        selected_columns
    ].copy()

    # Expand date columns.
    date_columns = audit[
        "date_columns"
    ]

    if date_columns:
        X = expand_date_columns(
            X,
            date_columns,
        )

    # Remove columns that are completely empty after
    # transformation.
    empty_columns = [
        column
        for column in X.columns
        if X[column].isna().all()
    ]

    if empty_columns:
        X = X.drop(
            columns=empty_columns
        )

        audit["excluded_features"].extend(
            empty_columns
        )

        audit["usable_features"] = [
            column
            for column in audit[
                "usable_features"
            ]
            if column not in empty_columns
        ]

    numeric_columns = X.select_dtypes(
        include=[
            "number",
            "bool",
        ]
    ).columns.tolist()

    categorical_columns = [
        column
        for column in X.columns
        if column not in numeric_columns
    ]

    if not numeric_columns and not categorical_columns:
        raise ValueError(
            "No usable feature columns were found after "
            "feature auditing."
        )

    return (
        X,
        y,
        numeric_columns,
        categorical_columns,
        audit,
    )


# ============================================================
# PREPROCESSOR
# ============================================================


def build_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> ColumnTransformer:
    """
    Create the preprocessing pipeline.
    """
    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    transformers = []

    if numeric_columns:
        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_columns,
            )
        )

    if categorical_columns:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            )
        )

    if not transformers:
        raise ValueError(
            "No usable feature columns were found."
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


# ============================================================
# MODELS
# ============================================================


def get_models(
    problem_type: str,
) -> dict[str, Any]:
    """
    Return the models used by the Model Lab.
    """
    if problem_type == "classification":
        return {
            "Logistic Regression": LogisticRegression(
                max_iter=2000,
                random_state=42,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            ),
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            ),
        }

    if problem_type == "regression":
        return {
            "Ridge Regression": Ridge(),
            "Random Forest": RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            ),
            "Extra Trees": ExtraTreesRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            ),
        }

    raise ValueError(
        f"Unsupported problem type: {problem_type}"
    )


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================


def _safe_train_test_split(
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
    Perform a train/test split.

    Classification uses stratification when every class
    has enough samples.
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


# ============================================================
# CLASSIFICATION METRICS
# ============================================================


def _classification_metrics(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """
    Calculate classification metrics.
    """
    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )

    metrics: dict[str, Any] = {
        "accuracy": round(
            float(accuracy),
            4,
        ),
        "f1_score": round(
            float(f1),
            4,
        ),
    }

    try:
        probabilities = model.predict_proba(
            X_test
        )

        if probabilities.shape[1] == 2:
            auc = roc_auc_score(
                y_test,
                probabilities[:, 1],
            )

            metrics["roc_auc"] = round(
                float(auc),
                4,
            )

        elif probabilities.shape[1] > 2:
            auc = roc_auc_score(
                y_test,
                probabilities,
                multi_class="ovr",
            )

            metrics["roc_auc"] = round(
                float(auc),
                4,
            )

    except Exception:
        metrics["roc_auc"] = None

    return metrics


# ============================================================
# REGRESSION METRICS
# ============================================================


def _regression_metrics(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """
    Calculate regression metrics.
    """
    predictions = model.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions,
    )

    rmse = float(
        np.sqrt(
            mean_squared_error(
                y_test,
                predictions,
            )
        )
    )

    r2 = r2_score(
        y_test,
        predictions,
    )

    return {
        "mae": round(
            float(mae),
            4,
        ),
        "rmse": round(
            float(rmse),
            4,
        ),
        "r2_score": round(
            float(r2),
            4,
        ),
    }


# ============================================================
# FEATURE IMPORTANCE
# ============================================================


def _get_feature_importance(
    pipeline: Pipeline,
) -> list[dict[str, Any]]:
    """
    Extract feature importance from tree-based models.
    """
    model = pipeline.named_steps[
        "model"
    ]

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    if not hasattr(
        model,
        "feature_importances_",
    ):
        return []

    try:
        feature_names = (
            preprocessor.get_feature_names_out()
        )

        importances = (
            model.feature_importances_
        )

        items = []

        for name, importance in zip(
            feature_names,
            importances,
        ):
            clean_name = (
                str(name)
                .replace(
                    "numeric__",
                    "",
                )
                .replace(
                    "categorical__",
                    "",
                )
            )

            items.append(
                {
                    "feature": clean_name,
                    "importance": round(
                        float(importance),
                        6,
                    ),
                }
            )

        items.sort(
            key=lambda item: item[
                "importance"
            ],
            reverse=True,
        )

        return items[:20]

    except Exception:
        return []


# ============================================================
# TRAIN MODELS
# ============================================================


def train_models(
    file_path: str,
    target_column: str,
    test_size: float = 0.2,
) -> dict[str, Any]:
    """
    Train and compare multiple ML models.

    Feature processing includes:
    - identifier exclusion
    - potential target leakage exclusion
    - date feature engineering
    - missing-value imputation
    - numerical scaling
    - categorical one-hot encoding
    """
    if not 0.1 <= test_size <= 0.4:
        raise ValueError(
            "test_size must be between 0.1 and 0.4."
        )

    df = load_dataset(
        file_path
    )

    if len(df) < 20:
        raise ValueError(
            "At least 20 rows are recommended for model training."
        )

    (
        X,
        y,
        numeric_columns,
        categorical_columns,
        feature_audit,
    ) = prepare_features(
        df,
        target_column,
    )

    problem_type = detect_target_type(
        y
    )

    # Remove rows where target is missing.
    valid_target = ~y.isna()

    X = X.loc[
        valid_target
    ].copy()

    y = y.loc[
        valid_target
    ].copy()

    if len(X) < 20:
        raise ValueError(
            "Not enough rows remain after removing missing targets."
        )

    if problem_type == "classification":
        if y.nunique() < 2:
            raise ValueError(
                "Classification requires at least two target classes."
            )

        class_counts = y.value_counts()

        if class_counts.min() < 2:
            raise ValueError(
                "Every classification class must contain at least "
                "two records."
            )

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = _safe_train_test_split(
        X,
        y,
        problem_type,
        test_size,
    )

    models = get_models(
        problem_type
    )

    results = []

    for model_name, estimator in models.items():
        preprocessor = build_preprocessor(
            numeric_columns,
            categorical_columns,
        )

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    preprocessor,
                ),
                (
                    "model",
                    estimator,
                ),
            ]
        )

        pipeline.fit(
            X_train,
            y_train,
        )

        if problem_type == "classification":
            metrics = _classification_metrics(
                pipeline,
                X_test,
                y_test,
            )
        else:
            metrics = _regression_metrics(
                pipeline,
                X_test,
                y_test,
            )

        feature_importance = (
            _get_feature_importance(
                pipeline
            )
        )

        model_id = str(
            uuid.uuid4()
        )

        model_path = os.path.join(
            MODEL_DIR,
            f"{model_id}.joblib",
        )

        joblib.dump(
            pipeline,
            model_path,
        )

        results.append(
            {
                "model_id": model_id,
                "model_name": model_name,
                "metrics": metrics,
                "feature_importance": feature_importance,
            }
        )

    if problem_type == "classification":
        ranking_metric = "f1_score"
    else:
        ranking_metric = "r2_score"

    def ranking_value(
        item: dict[str, Any],
    ) -> float:
        value = item[
            "metrics"
        ].get(
            ranking_metric
        )

        if value is None:
            return float("-inf")

        return float(value)

    ranked_results = sorted(
        results,
        key=ranking_value,
        reverse=True,
    )

    best_model = (
        ranked_results[0]
        if ranked_results
        else None
    )

    # Update the audit with transformed feature names.
    transformed_numeric = (
        numeric_columns.copy()
    )

    transformed_categorical = (
        categorical_columns.copy()
    )

    feature_audit[
        "transformed_numeric_features"
    ] = transformed_numeric

    feature_audit[
        "transformed_categorical_features"
    ] = transformed_categorical

    return {
        "problem_type": problem_type,
        "target_column": target_column,
        "rows_used": len(X),
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "numeric_features": numeric_columns,
        "categorical_features": categorical_columns,
        "feature_audit": feature_audit,
        "models": ranked_results,
        "best_model": best_model,
    }


# ============================================================
# MODEL LOADING
# ============================================================


def load_model(
    model_id: str,
) -> Pipeline:
    """
    Load a previously trained model.
    """
    safe_model_id = os.path.basename(
        model_id
    )

    if safe_model_id.endswith(
        ".joblib"
    ):
        filename = safe_model_id
    else:
        filename = (
            f"{safe_model_id}.joblib"
        )

    model_path = os.path.join(
        MODEL_DIR,
        filename,
    )

    if not os.path.exists(
        model_path
    ):
        raise FileNotFoundError(
            "Saved model was not found."
        )

    model = joblib.load(
        model_path
    )

    if not isinstance(
        model,
        Pipeline,
    ):
        raise ValueError(
            "Saved model is not a valid sklearn Pipeline."
        )

    return model