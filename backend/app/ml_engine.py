from __future__ import annotations

import os
import logging
import math
from time import perf_counter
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
from threadpoolctl import threadpool_limits


logger = logging.getLogger("uvicorn.error")

# Resource-conscious defaults for laptops and small cloud instances.
MAX_CATEGORIES = 32
MAX_TARGET_CLASSES = 50
MAX_ENCODED_CELLS = 12_000_000
TREE_COUNT = 100
TREE_MAX_DEPTH = 14
TREE_MAX_LEAVES = 256
TRAINING_THREADS = min(2, os.cpu_count() or 1)
DATE_SAMPLE_SIZE = 128
DATE_SHAPE = re.compile(
    r"^\s*(?:[0-9]{4}[-/.][0-9]{1,2}[-/.][0-9]{1,2}"
    r"|[0-9]{1,2}[-/.][0-9]{1,2}[-/.][0-9]{2,4}"
    r"|[0-9]{1,2}[ -][A-Za-z]{3,9}[ ,-]+[0-9]{2,4}"
    r"|[A-Za-z]{3,9}[ -][0-9]{1,2}[ ,-]+[0-9]{2,4})",
    re.IGNORECASE,
)

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
)



# ============================================================
# DATA LOADING
# ============================================================


def load_dataset(file_path: str) -> pd.DataFrame:
    """Read local or Neon-hosted datasets through the common loader."""
    from app.profiler import load_dataset as read_dataset

    return read_dataset(file_path)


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


def is_date_like_column(series: pd.Series) -> bool:
    """Check a small representative sample; never parse all text columns."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series):
        return False

    nonmissing = series.dropna()
    if len(nonmissing) < 5:
        return False

    sample = (
        nonmissing.sample(n=DATE_SAMPLE_SIZE, random_state=42)
        if len(nonmissing) > DATE_SAMPLE_SIZE
        else nonmissing
    )
    strings = sample.astype(str).str.strip()
    # Avoid passing product names, regions, codes, or arbitrary text to dateutil.
    shaped = strings.str.match(DATE_SHAPE, na=False)
    if float(shaped.mean()) < 0.8:
        return False

    try:
        parsed = pd.to_datetime(
            strings[shaped], format="mixed", errors="coerce", utc=True
        )
        return float(parsed.notna().sum()) / len(strings) >= 0.8
    except (ValueError, TypeError, OverflowError):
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
                    handle_unknown="infrequent_if_exist",
                    max_categories=MAX_CATEGORIES,
                    min_frequency=2,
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
                max_iter=500,
                random_state=42,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=TREE_COUNT,
                max_depth=TREE_MAX_DEPTH,
                max_leaf_nodes=TREE_MAX_LEAVES,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=TRAINING_THREADS,
            ),
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=TREE_COUNT,
                max_depth=TREE_MAX_DEPTH,
                max_leaf_nodes=TREE_MAX_LEAVES,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=TRAINING_THREADS,
            ),
        }

    if problem_type == "regression":
        return {
            "Ridge Regression": Ridge(),
            "Random Forest": RandomForestRegressor(
                max_features=0.5,
                n_estimators=TREE_COUNT,
                max_depth=TREE_MAX_DEPTH,
                max_leaf_nodes=TREE_MAX_LEAVES,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=TRAINING_THREADS,
            ),
            "Extra Trees": ExtraTreesRegressor(
                max_features=0.5,
                n_estimators=TREE_COUNT,
                max_depth=TREE_MAX_DEPTH,
                max_leaf_nodes=TREE_MAX_LEAVES,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=TRAINING_THREADS,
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
    *,
    output_dir: str | None = None,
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

    start_time = perf_counter()
    df = load_dataset(file_path)
    logger.info("[ML engine] Loaded %s rows, %s columns; auditing features",
                len(df), len(df.columns))

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' does not exist.")
    if is_identifier_like_column(df[target_column]) or is_date_like_column(df[target_column]):
        raise ValueError("Select a meaningful numeric or categorical target rather than an identifier or date.")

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
        class_count = int(y.nunique())
        if class_count > MAX_TARGET_CLASSES:
            raise ValueError(
                f"The selected target has {class_count} classes; choose a target with "
                f"at most {MAX_TARGET_CLASSES} classes, or clean numeric values before regression."
            )
        test_rows = math.ceil(len(y) * test_size)
        if min(test_rows, len(y) - test_rows) < class_count:
            raise ValueError("The selected test split is too small for the number of target classes.")
        if class_count < 2:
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

    # A conservative bound for the dense preprocessing matrix. It avoids
    # memory exhaustion without silently dropping training rows.
    estimated_features = len(numeric_columns) + sum(
        max(1, min(MAX_CATEGORIES, int(X_train[column].nunique(dropna=True))))
        for column in categorical_columns
    )
    if len(X) * estimated_features > MAX_ENCODED_CELLS:
        raise ValueError(
            "This dataset is too large or wide for the current training memory limit. "
            "Remove unnecessary columns or use a smaller dataset."
        )
    logger.info("[ML engine] Prepared %s training rows, %s test rows, up to %s encoded features in %.2fs",
                len(X_train), len(X_test), estimated_features, perf_counter() - start_time)
    feature_audit["training_profile"] = {
        "max_categories_per_feature": MAX_CATEGORIES,
        "tree_count": TREE_COUNT,
        "tree_max_depth": TREE_MAX_DEPTH,
        "tree_max_leaf_nodes": TREE_MAX_LEAVES,
        "threads": TRAINING_THREADS,
    }
    models = get_models(problem_type)

    results = []
    artifact_dir = output_dir if output_dir is not None else MODEL_DIR
    os.makedirs(artifact_dir, exist_ok=True)

    for model_index, (model_name, estimator) in enumerate(models.items(), 1):
        model_start = perf_counter()
        logger.info("[ML engine] Training model %s/%s: %s", model_index, len(models), model_name)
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

        # BLAS and tree workers are bounded; retain the identical held-out
        # validation split for all three algorithms.
        with threadpool_limits(limits=TRAINING_THREADS):
            pipeline.fit(X_train, y_train)
            logger.info("[ML engine] %s fitted in %.2fs; evaluating",
                        model_name, perf_counter() - model_start)
            if problem_type == "classification":
                metrics = _classification_metrics(pipeline, X_test, y_test)
            else:
                metrics = _regression_metrics(pipeline, X_test, y_test)

        feature_importance = (
            _get_feature_importance(
                pipeline
            )
        )

        model_id = str(
            uuid.uuid4()
        )

        model_path = os.path.join(
            artifact_dir,
            f"{model_id}.joblib",
        )

        joblib.dump(pipeline, model_path, compress=3)
        logger.info("[ML engine] %s complete in %.2fs; artifact %.2f MiB",
                    model_name, perf_counter() - model_start,
                    os.path.getsize(model_path) / (1024 * 1024))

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
    model_path: str | None = None,
    *,
    user_id: int | None = None,
    dataset_id: int | None = None,
) -> Pipeline:
    """Load the server-trained model from cloud storage or a legacy file."""
    from app.model_storage import local_model_path

    with local_model_path(
        model_id,
        model_path,
        user_id=user_id,
        dataset_id=dataset_id,
    ) as path:
        model = joblib.load(path)

    if not isinstance(model, Pipeline):
        raise ValueError("Saved model is not a valid sklearn Pipeline.")

    return model
