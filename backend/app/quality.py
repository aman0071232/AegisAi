import pandas as pd


def analyze_data_quality(df: pd.DataFrame) -> dict:
    total_rows = len(df)
    total_cells = df.shape[0] * df.shape[1]

    # -----------------------------
    # Missing values
    # -----------------------------
    missing_values = {}

    for column in df.columns:
        missing_count = int(df[column].isna().sum())

        missing_values[str(column)] = {
            "count": missing_count,
            "percentage": round(
                (missing_count / total_rows) * 100, 2
            ) if total_rows > 0 else 0
        }

    total_missing = int(df.isna().sum().sum())

    missing_percentage = round(
        (total_missing / total_cells) * 100, 2
    ) if total_cells > 0 else 0

    # -----------------------------
    # Duplicate rows
    # -----------------------------
    duplicate_rows = int(df.duplicated().sum())

    duplicate_percentage = round(
        (duplicate_rows / total_rows) * 100, 2
    ) if total_rows > 0 else 0

    # -----------------------------
    # Constant columns
    # -----------------------------
    constant_columns = []

    for column in df.columns:
        if df[column].nunique(dropna=False) <= 1:
            constant_columns.append(str(column))

    # -----------------------------
    # High-cardinality columns
    # -----------------------------
    high_cardinality_columns = []

    for column in df.columns:
        unique_count = df[column].nunique(dropna=True)

        if total_rows > 0:
            unique_percentage = (unique_count / total_rows) * 100

            if unique_percentage >= 90:
                high_cardinality_columns.append({
                    "column": str(column),
                    "unique_values": int(unique_count),
                    "percentage": round(unique_percentage, 2)
                })

    # -----------------------------
    # Numeric outliers using IQR
    # -----------------------------
    outliers = {}

    numeric_columns = df.select_dtypes(include="number").columns

    for column in numeric_columns:
        series = df[column].dropna()

        if len(series) < 4:
            outliers[str(column)] = 0
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_count = int(
            ((series < lower_bound) | (series > upper_bound)).sum()
        )

        outliers[str(column)] = outlier_count

    # -----------------------------
    # Quality score
    # -----------------------------
    score = 100

    # Penalize missing values
    score -= min(missing_percentage * 0.5, 30)

    # Penalize duplicates
    score -= min(duplicate_percentage * 0.3, 15)

    # Penalize constant columns
    score -= min(len(constant_columns) * 5, 15)

    # Penalize high-cardinality columns
    score -= min(len(high_cardinality_columns) * 3, 10)

    score = max(0, min(100, round(score, 2)))

    return {
        "quality_score": score,
        "total_rows": total_rows,
        "total_columns": int(df.shape[1]),
        "missing_values": missing_values,
        "total_missing_values": total_missing,
        "missing_percentage": missing_percentage,
        "duplicate_rows": duplicate_rows,
        "duplicate_percentage": duplicate_percentage,
        "constant_columns": constant_columns,
        "high_cardinality_columns": high_cardinality_columns,
        "numeric_outliers": outliers
    }