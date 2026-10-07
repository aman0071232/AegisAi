import pandas as pd
from sklearn.ensemble import IsolationForest

from app.profiler import load_dataset


def detect_anomalies(file_path: str) -> dict:
    df = load_dataset(file_path)

    numeric_df = df.select_dtypes(include="number").copy()

    if numeric_df.empty:
        return {
            "available": False,
            "message": "No numeric columns available for anomaly detection",
            "total_rows": int(len(df)),
            "anomalies": 0,
            "anomaly_percentage": 0,
            "anomaly_indices": []
        }

    # Replace missing values with column medians
    numeric_df = numeric_df.fillna(numeric_df.median())

    # Remove columns that still cannot be used
    numeric_df = numeric_df.dropna(axis=1, how="all")

    if numeric_df.empty or len(numeric_df) < 5:
        return {
            "available": False,
            "message": "Not enough numeric data for reliable anomaly detection",
            "total_rows": int(len(df)),
            "anomalies": 0,
            "anomaly_percentage": 0,
            "anomaly_indices": []
        }

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42
    )

    predictions = model.fit_predict(numeric_df)

    anomaly_mask = predictions == -1

    anomaly_indices = [
        int(index)
        for index in numeric_df.index[anomaly_mask]
    ]

    anomaly_count = int(anomaly_mask.sum())
    total_rows = len(numeric_df)

    anomaly_percentage = round(
        (anomaly_count / total_rows) * 100,
        2
    ) if total_rows > 0 else 0

    return {
        "available": True,
        "total_rows": int(len(df)),
        "numeric_columns": [
            str(column)
            for column in numeric_df.columns
        ],
        "anomalies": anomaly_count,
        "normal_rows": int(total_rows - anomaly_count),
        "anomaly_percentage": anomaly_percentage,
        "anomaly_indices": anomaly_indices
    }