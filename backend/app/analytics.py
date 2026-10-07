import math
from typing import Any

import pandas as pd

from app.profiler import load_dataset


def clean_value(value: Any):
    """
    Convert pandas/numpy values into JSON-safe Python values.
    """

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass

    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None

    return value


def analyze_column(
    df: pd.DataFrame,
    column: str
) -> dict:

    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' does not exist"
        )

    series = df[column]

    result = {
        "column": column,
        "dtype": str(series.dtype),
        "count": int(series.count()),
        "missing": int(series.isna().sum()),
        "unique": int(series.nunique(dropna=True))
    }

    # Numeric statistics
    if pd.api.types.is_numeric_dtype(series):

        clean_series = series.dropna()

        if not clean_series.empty:
            result.update({
                "type": "numeric",
                "sum": clean_value(clean_series.sum()),
                "mean": clean_value(clean_series.mean()),
                "median": clean_value(clean_series.median()),
                "minimum": clean_value(clean_series.min()),
                "maximum": clean_value(clean_series.max()),
                "standard_deviation": clean_value(
                    clean_series.std()
                )
            })

        else:
            result["type"] = "numeric"

    else:

        result["type"] = "categorical"

        value_counts = (
            series
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .head(10)
        )

        result["top_values"] = [
            {
                "value": str(value),
                "count": int(count)
            }
            for value, count in value_counts.items()
        ]

    return result


def correlation_analysis(
    df: pd.DataFrame,
    column1: str,
    column2: str
) -> dict:

    if column1 not in df.columns:
        raise ValueError(
            f"Column '{column1}' does not exist"
        )

    if column2 not in df.columns:
        raise ValueError(
            f"Column '{column2}' does not exist"
        )

    if not pd.api.types.is_numeric_dtype(df[column1]):
        raise ValueError(
            f"Column '{column1}' must be numeric"
        )

    if not pd.api.types.is_numeric_dtype(df[column2]):
        raise ValueError(
            f"Column '{column2}' must be numeric"
        )

    correlation = df[column1].corr(df[column2])

    return {
        "column1": column1,
        "column2": column2,
        "correlation": clean_value(correlation)
    }


def dataset_summary(file_path: str) -> dict:

    df = load_dataset(file_path)

    numeric_columns = [
        str(column)
        for column in df.select_dtypes(
            include="number"
        ).columns
    ]

    categorical_columns = [
        str(column)
        for column in df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns
    ]

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "column_names": [
            str(column)
            for column in df.columns
        ]
    }