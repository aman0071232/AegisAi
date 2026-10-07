import math
import pandas as pd

from app.profiler import load_dataset


def clean_for_json(value):
    """
    Convert pandas/numpy values into JSON-safe Python values.
    NaN and infinite values become None.
    """
    if value is None:
        return None

    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None

    return value


def analyze_eda(file_path: str) -> dict:
    df = load_dataset(file_path)

    numeric_columns = df.select_dtypes(include="number").columns
    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns

    # --------------------------------
    # Numeric analysis
    # --------------------------------
    numeric_analysis = {}

    for column in numeric_columns:
        series = df[column].dropna()

        if series.empty:
            numeric_analysis[str(column)] = {
                "count": 0,
                "mean": None,
                "median": None,
                "std": None,
                "min": None,
                "max": None,
                "q1": None,
                "q3": None
            }
            continue

        numeric_analysis[str(column)] = {
            "count": int(series.count()),
            "mean": clean_for_json(round(float(series.mean()), 4)),
            "median": clean_for_json(round(float(series.median()), 4)),
            "std": clean_for_json(round(float(series.std()), 4)),
            "min": clean_for_json(round(float(series.min()), 4)),
            "max": clean_for_json(round(float(series.max()), 4)),
            "q1": clean_for_json(round(float(series.quantile(0.25)), 4)),
            "q3": clean_for_json(round(float(series.quantile(0.75)), 4))
        }

    # --------------------------------
    # Numeric distributions
    # --------------------------------
    numeric_distributions = {}

    for column in numeric_columns:
        series = df[column].dropna()

        if series.empty:
            numeric_distributions[str(column)] = []
            continue

        histogram = pd.cut(
            series,
            bins=min(10, max(1, series.nunique())),
            include_lowest=True
        )

        distribution = (
            histogram
            .value_counts()
            .sort_index()
        )

        numeric_distributions[str(column)] = [
            {
                "range": str(interval),
                "count": int(count)
            }
            for interval, count in distribution.items()
        ]

    # --------------------------------
    # Categorical analysis
    # --------------------------------
    categorical_analysis = {}

    for column in categorical_columns:
        value_counts = (
            df[column]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .head(10)
        )

        categorical_analysis[str(column)] = [
            {
                "value": str(value),
                "count": int(count),
                "percentage": round(
                    (int(count) / len(df)) * 100,
                    2
                ) if len(df) > 0 else 0
            }
            for value, count in value_counts.items()
        ]

    # --------------------------------
    # Correlation matrix
    # --------------------------------
    correlation_matrix = {}

    if len(numeric_columns) >= 2:
        correlation = df[numeric_columns].corr()

        for column in correlation.columns:
            correlation_matrix[str(column)] = {
                str(other_column): clean_for_json(
                    round(float(value), 4)
                )
                for other_column, value in correlation[column].items()
            }

    # --------------------------------
    # Dataset overview
    # --------------------------------
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric_columns": [str(column) for column in numeric_columns],
        "categorical_columns": [str(column) for column in categorical_columns],
        "numeric_analysis": numeric_analysis,
        "numeric_distributions": numeric_distributions,
        "categorical_analysis": categorical_analysis,
        "correlation_matrix": correlation_matrix
    }