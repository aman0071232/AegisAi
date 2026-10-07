from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from app.profiler import load_dataset


MIN_ROWS = 20
MIN_NUMERIC_COLUMNS = 2
N_ESTIMATORS = 200
RANDOM_STATE = 42


def _json_value(value: Any) -> Any:
    """Convert pandas / NumPy values into JSON-safe Python values."""
    if pd.isna(value):
        return None

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        value = float(value)
        if not np.isfinite(value):
            return None
        return round(value, 6)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    return value


def _numeric_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Prepare numeric data for the anomaly model."""
    numeric_columns = df.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    if len(numeric_columns) < MIN_NUMERIC_COLUMNS:
        return pd.DataFrame(index=df.index), numeric_columns

    numeric = df[numeric_columns].copy()

    for column in numeric_columns:
        numeric[column] = pd.to_numeric(
            numeric[column],
            errors="coerce",
        )

        median = numeric[column].median()

        if pd.isna(median):
            median = 0.0

        numeric[column] = numeric[column].fillna(median)

    return numeric, numeric_columns


def _robust_deviation(
    numeric: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate absolute robust deviation for every row/feature.

    IQR-based scaling is preferred because extreme values are common
    in anomaly-analysis datasets.
    """
    deviations: dict[str, pd.Series] = {}

    for column in numeric.columns:
        series = numeric[column].astype(float)

        median = float(series.median())
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1

        if not np.isfinite(iqr) or iqr <= 1e-12:
            std = float(series.std(ddof=0))

            if not np.isfinite(std) or std <= 1e-12:
                scale = 1.0
            else:
                scale = std
        else:
            scale = iqr / 1.349

        deviations[column] = (
            (series - median).abs() / scale
        )

    return pd.DataFrame(
        deviations,
        index=numeric.index,
    )


def _driver_details(
    row: pd.Series,
    deviations: pd.DataFrame,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Return the strongest feature-level reasons for a flagged row."""
    values: list[dict[str, Any]] = []

    for column in deviations.columns:
        deviation = float(deviations.loc[row.name, column])

        if not np.isfinite(deviation):
            continue

        values.append(
            {
                "feature": column,
                "deviation": round(deviation, 4),
                "value": _json_value(row[column]),
            }
        )

    values.sort(
        key=lambda item: item["deviation"],
        reverse=True,
    )

    top = values[:top_n]

    total = sum(
        item["deviation"]
        for item in top
    )

    for item in top:
        if total > 0:
            item["contribution_percentage"] = round(
                item["deviation"] / total * 100,
                2,
            )
        else:
            item["contribution_percentage"] = 0.0

    return top


def _severity(
    anomaly_strength: float,
    all_strengths: np.ndarray,
) -> str:
    """Assign an investigation priority from the model score."""
    if len(all_strengths) == 0:
        return "moderate"

    critical_threshold = float(
        np.percentile(all_strengths, 95)
    )
    high_threshold = float(
        np.percentile(all_strengths, 85)
    )

    if anomaly_strength >= critical_threshold:
        return "critical"

    if anomaly_strength >= high_threshold:
        return "high"

    return "moderate"


def investigate_anomalies(
    file_path: str,
    limit: int = 50,
    top_drivers: int = 5,
) -> dict[str, Any]:
    """
    Build a detailed, verified anomaly-investigation payload.

    This keeps the existing /anomalies endpoint untouched while adding:
    - Isolation Forest score
    - normalized anomaly score
    - severity
    - top feature-level drivers
    - original row values
    - summary statistics for the investigation UI
    """
    df = load_dataset(file_path)

    total_rows = int(len(df))

    if total_rows < MIN_ROWS:
        return {
            "available": False,
            "reason": (
                f"Anomaly investigation requires at least "
                f"{MIN_ROWS} rows."
            ),
            "total_rows": total_rows,
            "numeric_columns": [],
            "anomalies": 0,
            "normal_rows": total_rows,
            "anomaly_percentage": 0.0,
            "records": [],
            "severity_counts": {
                "critical": 0,
                "high": 0,
                "moderate": 0,
            },
        }

    numeric, numeric_columns = _numeric_frame(df)

    if len(numeric_columns) < MIN_NUMERIC_COLUMNS:
        return {
            "available": False,
            "reason": (
                "At least two numeric columns are required "
                "for anomaly investigation."
            ),
            "total_rows": total_rows,
            "numeric_columns": numeric_columns,
            "anomalies": 0,
            "normal_rows": total_rows,
            "anomaly_percentage": 0.0,
            "records": [],
            "severity_counts": {
                "critical": 0,
                "high": 0,
                "moderate": 0,
            },
        }

    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination="auto",
        random_state=RANDOM_STATE,
    )

    labels = model.fit_predict(numeric)

    # IsolationForest decision_function:
    # larger = more normal, smaller = more anomalous.
    decision_scores = model.decision_function(numeric)
    anomaly_strengths = -decision_scores

    anomaly_mask = labels == -1
    anomaly_indices = np.flatnonzero(anomaly_mask)

    anomaly_count = int(len(anomaly_indices))
    normal_count = int(total_rows - anomaly_count)

    anomaly_percentage = round(
        anomaly_count / total_rows * 100,
        2,
    ) if total_rows else 0.0

    strength_min = float(np.min(anomaly_strengths))
    strength_max = float(np.max(anomaly_strengths))

    if strength_max - strength_min <= 1e-12:
        normalized_scores = np.zeros_like(
            anomaly_strengths,
            dtype=float,
        )
    else:
        normalized_scores = (
            (anomaly_strengths - strength_min)
            / (strength_max - strength_min)
            * 100
        )

    deviations = _robust_deviation(numeric)

    severity_counts = {
        "critical": 0,
        "high": 0,
        "moderate": 0,
    }

    records: list[dict[str, Any]] = []

    # Sort flagged rows from most anomalous to least anomalous.
    sorted_indices = sorted(
        anomaly_indices.tolist(),
        key=lambda index: anomaly_strengths[index],
        reverse=True,
    )

    selected_indices = sorted_indices[: max(1, int(limit))]

    for index in selected_indices:
        row = df.iloc[index]

        strength = float(
            anomaly_strengths[index]
        )

        severity = _severity(
            anomaly_strength=strength,
            all_strengths=anomaly_strengths,
        )

        severity_counts[severity] += 1

        original_values = {
            str(column): _json_value(row[column])
            for column in df.columns
        }

        drivers = _driver_details(
            row=row,
            deviations=deviations,
            top_n=top_drivers,
        )

        records.append(
            {
                "record_index": int(index),
                "severity": severity,
                "anomaly_score": round(
                    float(normalized_scores[index]),
                    2,
                ),
                "isolation_strength": round(
                    strength,
                    6,
                ),
                "decision_score": round(
                    float(decision_scores[index]),
                    6,
                ),
                "top_drivers": drivers,
                "values": original_values,
            }
        )

    feature_summary: list[dict[str, Any]] = []

    for column in numeric_columns:
        column_deviation = deviations[column]

        flagged_values = column_deviation.iloc[
            anomaly_indices
        ] if len(anomaly_indices) else pd.Series(
            dtype=float
        )

        feature_summary.append(
            {
                "feature": column,
                "median": _json_value(
                    numeric[column].median()
                ),
                "q1": _json_value(
                    numeric[column].quantile(0.25)
                ),
                "q3": _json_value(
                    numeric[column].quantile(0.75)
                ),
                "max_deviation": round(
                    float(column_deviation.max()),
                    4,
                ),
                "flagged_mean_deviation": round(
                    float(flagged_values.mean()),
                    4,
                ) if not flagged_values.empty else 0.0,
            }
        )

    feature_summary.sort(
        key=lambda item: item["flagged_mean_deviation"],
        reverse=True,
    )

    return {
        "available": True,
        "method": "Isolation Forest",
        "n_estimators": N_ESTIMATORS,
        "contamination": "auto",
        "random_state": RANDOM_STATE,
        "total_rows": total_rows,
        "numeric_columns": numeric_columns,
        "anomalies": anomaly_count,
        "normal_rows": normal_count,
        "anomaly_percentage": anomaly_percentage,
        "returned_records": len(records),
        "severity_counts": severity_counts,
        "feature_summary": feature_summary,
        "records": records,
        "note": (
            "Records are model-flagged observations, not confirmed "
            "data errors. Feature drivers describe unusual numerical "
            "deviation and are intended for investigation."
        ),
    }
