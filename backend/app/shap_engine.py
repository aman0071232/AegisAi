from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import joblib


def _get_model_type(model: Any) -> str:
    return type(model).__name__


def _get_transformed_feature_names(
    preprocessor: Any,
) -> list[str]:
    """
    Return human-readable names for features after preprocessing.

    Examples:
        num__Sales -> Sales
        cat__Region_North -> Region_North
    """
    try:
        names = preprocessor.get_feature_names_out()
    except Exception:
        return []

    cleaned: list[str] = []

    for name in names:
        value = str(name)

        if value.startswith("num__"):
            value = value[len("num__"):]
        elif value.startswith("cat__"):
            value = value[len("cat__"):]

        cleaned.append(value)

    return cleaned


def _is_date_engineered_column(
    column_name: str,
) -> tuple[str, str] | None:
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
            original = column_name[:-len(marker)]
            return original, suffix

    return None


def _expand_dates_for_model(
    dataframe: pd.DataFrame,
    expected_columns: list[str],
) -> pd.DataFrame:
    """
    Convert raw date columns into the calendar features used
    during AegisAI model training.

    This lets SHAP use the original uploaded dataset as a
    background/reference dataset even though the trained model
    expects engineered date columns.
    """
    df = dataframe.copy()

    date_columns: set[str] = set()

    for expected in expected_columns:
        parsed = _is_date_engineered_column(
            str(expected)
        )

        if parsed:
            original_column, _ = parsed
            date_columns.add(original_column)

    for date_column in date_columns:
        if date_column not in df.columns:
            continue

        parsed_dates = pd.to_datetime(
            df[date_column],
            errors="coerce",
        )

        df[f"{date_column}__year"] = (
            parsed_dates.dt.year
        )
        df[f"{date_column}__month"] = (
            parsed_dates.dt.month
        )
        df[f"{date_column}__day"] = (
            parsed_dates.dt.day
        )
        df[f"{date_column}__day_of_week"] = (
            parsed_dates.dt.dayofweek
        )
        df[f"{date_column}__quarter"] = (
            parsed_dates.dt.quarter
        )

        df.drop(
            columns=[date_column],
            inplace=True,
        )

    # Keep exactly the columns expected by the trained
    # preprocessing pipeline. Missing columns are represented
    # as NaN so the pipeline's imputer can handle them.
    for column in expected_columns:
        if column not in df.columns:
            df[column] = np.nan

    return df[expected_columns]


def _prepare_model_input(
    dataframe: pd.DataFrame,
    model: Any,
) -> pd.DataFrame:
    """
    Prepare a raw or already-engineered dataframe for the
    saved AegisAI sklearn Pipeline.
    """
    if not hasattr(model, "named_steps"):
        raise ValueError(
            "The saved model is not a supported sklearn pipeline."
        )

    if "preprocessor" not in model.named_steps:
        raise ValueError(
            "The saved model does not contain a preprocessor."
        )

    preprocessor = model.named_steps["preprocessor"]

    if not hasattr(preprocessor, "feature_names_in_"):
        raise ValueError(
            "The saved preprocessor does not contain "
            "feature metadata."
        )

    expected_columns = [
        str(column)
        for column in preprocessor.feature_names_in_
    ]

    return _expand_dates_for_model(
        dataframe,
        expected_columns,
    )


def _create_explainer(
    model: Any,
    background_transformed: Any,
):
    """
    Create the appropriate SHAP explainer for the underlying
    estimator.

    Linear models use LinearExplainer with a real dataset
    background. Tree models use TreeExplainer.
    """
    model_type = _get_model_type(model)

    if model_type in {
        "RandomForestRegressor",
        "RandomForestClassifier",
        "ExtraTreesRegressor",
        "ExtraTreesClassifier",
        "GradientBoostingRegressor",
        "GradientBoostingClassifier",
        "XGBRegressor",
        "XGBClassifier",
        "LGBMRegressor",
        "LGBMClassifier",
    }:
        return shap.TreeExplainer(model)

    if model_type in {
        "Ridge",
        "LinearRegression",
        "LogisticRegression",
        "Lasso",
        "ElasticNet",
    }:
        return shap.LinearExplainer(
            model,
            background_transformed,
        )

    # SHAP's generic Explainer can handle additional estimators,
    # although it may be slower.
    return shap.Explainer(
        model,
        background_transformed,
    )


def _normalize_shap_values(
    shap_values: Any,
) -> np.ndarray:
    """
    Convert different SHAP output formats into a single
    one-dimensional array for one prediction row.
    """
    if isinstance(shap_values, shap.Explanation):
        values = shap_values.values
    else:
        values = shap_values

    values = np.asarray(values)

    # Common shape:
    # (1, n_features)
    if values.ndim == 2:
        return values[0].astype(float)

    # Some classification explainers return:
    # (1, n_features, n_classes)
    if values.ndim == 3:
        return values[0, :, 0].astype(float)

    # Fallback.
    return values.reshape(-1).astype(float)


def _get_base_value(
    explainer: Any,
    shap_explanation: Any,
    output_index: int = 0,
) -> float:
    """
    Extract the SHAP expected/base value.
    """
    if isinstance(
        shap_explanation,
        shap.Explanation,
    ):
        base = shap_explanation.base_values

        if base is not None:
            array = np.asarray(base)

            if array.size:
                return float(array.reshape(-1)[
                    min(output_index, array.size - 1)
                ])

    expected = getattr(
        explainer,
        "expected_value",
        0.0,
    )

    array = np.asarray(expected)

    if array.size == 0:
        return 0.0

    return float(
        array.reshape(-1)[
            min(output_index, array.size - 1)
        ]
    )


def _get_prediction(
    model: Any,
    dataframe: pd.DataFrame,
) -> float:
    predictions = model.predict(dataframe)

    if len(predictions) == 0:
        raise ValueError(
            "The model returned no prediction."
        )

    value = predictions[0]

    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass

    return float(value)


def _create_feature_items(
    feature_names: list[str],
    shap_values: np.ndarray,
    top_n: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Build sorted SHAP feature information.
    """
    items: list[dict[str, Any]] = []

    for index, feature_name in enumerate(feature_names):
        if index >= len(shap_values):
            break

        value = float(shap_values[index])

        items.append(
            {
                "feature": str(feature_name),
                "shap_value": round(value, 6),
                "impact": round(abs(value), 6),
                "direction": (
                    "positive"
                    if value >= 0
                    else "negative"
                ),
            }
        )

    all_features = sorted(
        items,
        key=lambda item: item["impact"],
        reverse=True,
    )

    top_features = all_features[:max(1, top_n)]

    return top_features, all_features


def explain_dataframe(
    model_path: str,
    input_df: pd.DataFrame,
    background_df: pd.DataFrame | None = None,
    top_n: int = 10,
    *,
    model_pipeline: Any | None = None,
) -> dict[str, Any]:
    """
    Explain an arbitrary What-If dataframe using SHAP.

    IMPORTANT:
    The SHAP background is the original training/uploaded
    dataset when background_df is supplied. This is necessary
    for meaningful SHAP values.

    If background_df is omitted, the input row itself is used
    only as a fallback. The AegisAI API supplies the real
    dataset background.
    """
    if model_pipeline is None:
        model_file = Path(model_path)
        if not model_file.is_file():
            raise FileNotFoundError("Saved model file was not found.")
        model_pipeline = joblib.load(model_file)

    if not hasattr(
        model_pipeline,
        "named_steps",
    ):
        raise ValueError(
            "Saved model is not a supported sklearn pipeline."
        )

    if "preprocessor" not in model_pipeline.named_steps:
        raise ValueError(
            "Saved model does not contain a preprocessor."
        )

    if "model" not in model_pipeline.named_steps:
        raise ValueError(
            "Saved model does not contain a model step."
        )

    preprocessor = model_pipeline.named_steps[
        "preprocessor"
    ]

    estimator = model_pipeline.named_steps["model"]

    expected_columns = [
        str(column)
        for column in preprocessor.feature_names_in_
    ]

    # Prepare the What-If row.
    prepared_input = _prepare_model_input(
        input_df,
        model_pipeline,
    )

    # Prepare a real dataset background whenever available.
    if background_df is None or background_df.empty:
        prepared_background = prepared_input.copy()
    else:
        prepared_background = _prepare_model_input(
            background_df,
            model_pipeline,
        )

    # Keep background size reasonable for interactive requests.
    # The full dataset is only 603 rows in the current project,
    # but this cap also protects future larger uploads.
    if len(prepared_background) > 500:
        prepared_background = prepared_background.sample(
            n=500,
            random_state=42,
        )

    # Transform using the exact preprocessing pipeline.
    background_transformed = preprocessor.transform(
        prepared_background
    )

    input_transformed = preprocessor.transform(
        prepared_input
    )

    # Feature names after one-hot encoding/date engineering.
    feature_names = _get_transformed_feature_names(
        preprocessor
    )

    if not feature_names:
        feature_names = [
            f"feature_{index}"
            for index in range(
                input_transformed.shape[1]
            )
        ]

    # Create the SHAP explainer.
    explainer = _create_explainer(
        estimator,
        background_transformed,
    )

    # Compute SHAP values for the What-If row.
    shap_result = explainer(
        input_transformed
    )

    shap_values = _normalize_shap_values(
        shap_result
    )

    # Make sure feature names and values have matching length.
    feature_count = min(
        len(feature_names),
        len(shap_values),
    )

    feature_names = feature_names[:feature_count]
    shap_values = shap_values[:feature_count]

    top_features, all_features = _create_feature_items(
        feature_names,
        shap_values,
        top_n,
    )

    prediction = _get_prediction(
        model_pipeline,
        prepared_input,
    )

    base_value = _get_base_value(
        explainer,
        shap_result,
    )

    return {
        "model_name": _get_model_type(estimator),
        "prediction": round(prediction, 6),
        "base_value": round(base_value, 6),
        "feature_count": feature_count,
        "background_rows": int(
            len(prepared_background)
        ),
        "top_features": top_features,
        "all_features": all_features,
    }


def explain_model(
    file_path: str,
    model_id: str,
    row_index: int | None = None,
    top_n: int = 10,
    *,
    model_pipeline: Any | None = None,
) -> dict[str, Any]:
    """
    Explain a row from the original uploaded dataset.

    This is used by the existing model explanation flow.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    suffix = path.suffix.lower()

    if suffix == ".csv":
        dataframe = pd.read_csv(path)

    elif suffix in {".xlsx", ".xls"}:
        dataframe = pd.read_excel(path)

    else:
        raise ValueError(
            "Only CSV and Excel datasets are supported."
        )

    if dataframe.empty:
        raise ValueError(
            "The dataset is empty."
        )

    if row_index is None:
        row_index = 0

    if row_index < 0 or row_index >= len(dataframe):
        raise ValueError(
            f"row_index must be between 0 and "
            f"{len(dataframe) - 1}."
        )

    model_path = (
        Path(__file__).resolve().parent.parent
        / "models"
        / f"{model_id}.joblib"
    )

    result = explain_dataframe(
        model_path=str(model_path),
        input_df=dataframe.iloc[[row_index]],
        background_df=dataframe,
        top_n=top_n,
        model_pipeline=model_pipeline,
    )

    result["row_index"] = row_index

    return result
