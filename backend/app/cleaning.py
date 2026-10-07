from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ALLOWED_MISSING_STRATEGIES = {
    "mean",
    "median",
    "mode",
    "drop_rows",
    "forward_fill",
    "backward_fill",
}

ALLOWED_OUTLIER_STRATEGIES = {
    "cap_iqr",
    "remove_rows",
}

MAX_PREVIEW_ROWS = 12


def _load_dataframe(file_path: str) -> pd.DataFrame:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)

    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    raise ValueError(
        "Only CSV and Excel files are supported."
    )


def _save_dataframe(df: pd.DataFrame, file_path: str) -> None:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.suffix.lower() == ".csv":
        df.to_csv(path, index=False)
        return

    if path.suffix.lower() in {".xlsx", ".xls"}:
        df.to_excel(path, index=False)
        return

    raise ValueError(
        "Cleaned output must use CSV or Excel format."
    )


def _validate_columns(
    df: pd.DataFrame,
    columns: list[str],
) -> None:
    missing = [
        column
        for column in columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "Unknown column(s): "
            + ", ".join(missing)
        )


def _missing_count(df: pd.DataFrame) -> int:
    return int(df.isna().sum().sum())


def _duplicate_count(df: pd.DataFrame) -> int:
    return int(df.duplicated().sum())


def _numeric_outlier_counts(
    df: pd.DataFrame,
) -> dict[str, int]:
    counts: dict[str, int] = {}

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns

    for column in numeric_columns:
        series = pd.to_numeric(
            df[column],
            errors="coerce",
        ).dropna()

        if series.empty:
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1

        if iqr == 0:
            counts[str(column)] = 0
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = int(
            (
                (series < lower)
                | (series > upper)
            ).sum()
        )

        counts[str(column)] = count

    return counts


def _apply_missing_strategy(
    df: pd.DataFrame,
    column: str,
    strategy: str,
) -> int:
    before = int(df[column].isna().sum())

    if before == 0:
        return 0

    if strategy not in ALLOWED_MISSING_STRATEGIES:
        raise ValueError(
            f"Unsupported missing-value strategy: {strategy}"
        )

    if strategy == "drop_rows":
        df.dropna(
            subset=[column],
            inplace=True,
        )

    elif strategy == "mean":
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(
                f"Mean imputation requires a numeric column: {column}"
            )

        value = df[column].mean()

        if pd.isna(value):
            raise ValueError(
                f"Cannot calculate a mean for column: {column}"
            )

        df[column] = df[column].fillna(value)

    elif strategy == "median":
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(
                f"Median imputation requires a numeric column: {column}"
            )

        value = df[column].median()

        if pd.isna(value):
            raise ValueError(
                f"Cannot calculate a median for column: {column}"
            )

        df[column] = df[column].fillna(value)

    elif strategy == "mode":
        modes = df[column].mode(dropna=True)

        if modes.empty:
            raise ValueError(
                f"Cannot calculate a mode for column: {column}"
            )

        df[column] = df[column].fillna(modes.iloc[0])

    elif strategy == "forward_fill":
        df[column] = df[column].ffill()

    elif strategy == "backward_fill":
        df[column] = df[column].bfill()

    after = int(df[column].isna().sum())

    return max(before - after, 0)


def _apply_outlier_strategy(
    df: pd.DataFrame,
    column: str,
    strategy: str,
) -> dict[str, Any]:
    if strategy not in ALLOWED_OUTLIER_STRATEGIES:
        raise ValueError(
            f"Unsupported outlier strategy: {strategy}"
        )

    if column not in df.columns:
        raise ValueError(
            f"Unknown column: {column}"
        )

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(
            f"Outlier handling requires a numeric column: {column}"
        )

    series = pd.to_numeric(
        df[column],
        errors="coerce",
    )

    valid = series.dropna()

    if valid.empty:
        return {
            "column": column,
            "strategy": strategy,
            "affected_rows": 0,
            "lower_bound": None,
            "upper_bound": None,
        }

    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))
    iqr = q3 - q1

    if iqr == 0:
        return {
            "column": column,
            "strategy": strategy,
            "affected_rows": 0,
            "lower_bound": q1,
            "upper_bound": q3,
        }

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    mask = (
        (series < lower)
        | (series > upper)
    )

    affected_rows = int(mask.sum())

    if strategy == "cap_iqr":
        df.loc[series < lower, column] = lower
        df.loc[series > upper, column] = upper

    elif strategy == "remove_rows":
        df.drop(
            index=df.index[mask],
            inplace=True,
        )

    return {
        "column": column,
        "strategy": strategy,
        "affected_rows": affected_rows,
        "lower_bound": lower,
        "upper_bound": upper,
    }


def clean_dataframe(
    df: pd.DataFrame,
    missing_values: dict[str, str] | None = None,
    remove_duplicates: bool = False,
    outliers: dict[str, str] | None = None,
    drop_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Apply deterministic cleaning operations to a copy of the dataset.

    The original dataframe is never mutated.
    """

    cleaned = df.copy()

    missing_values = missing_values or {}
    outliers = outliers or {}
    drop_columns = drop_columns or []

    _validate_columns(
        cleaned,
        list(missing_values.keys())
        + list(outliers.keys())
        + list(drop_columns),
    )

    before_rows = len(cleaned)
    before_columns = len(cleaned.columns)
    before_missing = _missing_count(cleaned)
    before_duplicates = _duplicate_count(cleaned)
    before_outliers = _numeric_outlier_counts(cleaned)

    changes: list[dict[str, Any]] = []

    for column, strategy in missing_values.items():
        affected = _apply_missing_strategy(
            cleaned,
            column,
            strategy,
        )

        if affected:
            changes.append(
                {
                    "type": "missing_values",
                    "column": column,
                    "strategy": strategy,
                    "affected_values": affected,
                }
            )

    if remove_duplicates:
        duplicate_rows = _duplicate_count(cleaned)

        if duplicate_rows > 0:
            cleaned.drop_duplicates(
                inplace=True,
            )

            changes.append(
                {
                    "type": "duplicates",
                    "strategy": "remove",
                    "affected_rows": duplicate_rows,
                }
            )

    for column, strategy in outliers.items():
        result = _apply_outlier_strategy(
            cleaned,
            column,
            strategy,
        )

        if result["affected_rows"] > 0:
            changes.append(
                {
                    "type": "outliers",
                    **result,
                }
            )

    if drop_columns:
        cleaned.drop(
            columns=drop_columns,
            inplace=True,
        )

        changes.append(
            {
                "type": "columns",
                "strategy": "drop",
                "columns": drop_columns,
            }
        )

    after_missing = _missing_count(cleaned)
    after_duplicates = _duplicate_count(cleaned)
    after_outliers = _numeric_outlier_counts(cleaned)

    summary = {
        "before": {
            "rows": before_rows,
            "columns": before_columns,
            "missing_values": before_missing,
            "duplicate_rows": before_duplicates,
            "numeric_outliers": before_outliers,
        },
        "after": {
            "rows": len(cleaned),
            "columns": len(cleaned.columns),
            "missing_values": after_missing,
            "duplicate_rows": after_duplicates,
            "numeric_outliers": after_outliers,
        },
        "rows_removed": before_rows - len(cleaned),
        "columns_removed": before_columns - len(cleaned.columns),
        "changes": changes,
    }

    return cleaned, summary


def preview_cleaning(
    file_path: str,
    missing_values: dict[str, str] | None = None,
    remove_duplicates: bool = False,
    outliers: dict[str, str] | None = None,
    drop_columns: list[str] | None = None,
) -> dict[str, Any]:
    """
    Preview cleaning without writing anything to disk.
    """

    df = _load_dataframe(file_path)

    cleaned, summary = clean_dataframe(
        df=df,
        missing_values=missing_values,
        remove_duplicates=remove_duplicates,
        outliers=outliers,
        drop_columns=drop_columns,
    )

    return {
        "summary": summary,
        "columns": [
            str(column)
            for column in cleaned.columns
        ],
        "preview": (
            cleaned.head(MAX_PREVIEW_ROWS)
            .replace({np.nan: None})
            .to_dict(orient="records")
        ),
    }


def apply_cleaning(
    file_path: str,
    output_path: str,
    missing_values: dict[str, str] | None = None,
    remove_duplicates: bool = False,
    outliers: dict[str, str] | None = None,
    drop_columns: list[str] | None = None,
) -> dict[str, Any]:
    """
    Apply cleaning and save a new dataset.

    The original uploaded dataset remains untouched.
    """

    df = _load_dataframe(file_path)

    cleaned, summary = clean_dataframe(
        df=df,
        missing_values=missing_values,
        remove_duplicates=remove_duplicates,
        outliers=outliers,
        drop_columns=drop_columns,
    )

    _save_dataframe(
        cleaned,
        output_path,
    )

    return {
        "summary": summary,
        "output_path": output_path,
        "file_name": Path(output_path).name,
        "columns": [
            str(column)
            for column in cleaned.columns
        ],
    }
