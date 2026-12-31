import os
import math
import pandas as pd

from app.storage import get_file_stream


def clean_for_json(value):
    if value is None:
        return None

    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None

    return value


def load_dataset(file_path: str) -> pd.DataFrame:

    extension = os.path.splitext(file_path)[1].lower()

    # New datasets stored in Neon Object Storage
    if file_path.startswith("users/"):
        source = get_file_stream(file_path)

    # Existing datasets stored locally
    else:
        if not os.path.isfile(file_path):
            raise FileNotFoundError(
                f"Dataset file not found: {file_path}"
            )

        source = file_path

    if extension == ".csv":
        return pd.read_csv(source)

    if extension in {".xlsx", ".xls"}:
        return pd.read_excel(source)

    raise ValueError("Unsupported file format")


def profile_dataset(file_path: str) -> dict:

    df = load_dataset(file_path)

    columns = []

    for column in df.columns:
        columns.append({
            "name": str(column),
            "dtype": str(df[column].dtype),
            "missing": int(df[column].isna().sum()),
            "unique": int(df[column].nunique()),
        })

    numeric_summary = {}

    numeric_df = df.select_dtypes(include="number")

    if not numeric_df.empty:

        raw_summary = (
            numeric_df
            .describe()
            .round(2)
            .to_dict()
        )

        numeric_summary = {
            str(column): {
                str(stat): clean_for_json(value)
                for stat, value in statistics.items()
            }
            for column, statistics in raw_summary.items()
        }

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "column_details": columns,
        "numeric_summary": numeric_summary,
    }