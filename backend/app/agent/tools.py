from typing import Any

from app.analytics import analyze_column
from app.quality import analyze_data_quality
from app.eda import analyze_eda
from app.anomaly import detect_anomalies
from app.anomaly_investigation import investigate_anomalies
from app.profiler import load_dataset, profile_dataset


def column_analysis_tool(file_path: str, column: str) -> dict[str, Any]:
    df = load_dataset(file_path)
    result = analyze_column(df=df, column=column)
    return {"tool": "column_analysis", "column": column, "result": result}


def correlation_tool(file_path: str, column1: str, column2: str) -> dict[str, Any]:
    from app.analytics import correlation_analysis
    df = load_dataset(file_path)
    result = correlation_analysis(df=df, column1=column1, column2=column2)
    return {"tool": "correlation_analysis", "column1": column1, "column2": column2, "result": result}


def dataset_summary_tool(file_path: str) -> dict[str, Any]:
    from app.analytics import dataset_summary
    result = dataset_summary(file_path)
    return {"tool": "dataset_summary", "result": result}


def data_quality_tool(file_path: str) -> dict[str, Any]:
    df = load_dataset(file_path)
    result = analyze_data_quality(df)
    return {"tool": "data_quality", "result": result}


def eda_tool(file_path: str) -> dict[str, Any]:
    result = analyze_eda(file_path)
    return {"tool": "eda", "result": result}


def anomaly_detection_tool(file_path: str) -> dict[str, Any]:
    result = detect_anomalies(file_path)
    return {"tool": "anomaly_detection", "result": result}


def dataset_intelligence_tool(file_path: str, dataset_id: int | None = None) -> dict[str, Any]:
    """Build a compact, verified cross-module intelligence snapshot.

    Numerical evidence is computed locally from the current dataset and
    saved model artifacts. The LLM is not used to calculate these values.
    """
    df = load_dataset(file_path)
    profile = profile_dataset(file_path)
    quality = analyze_data_quality(df)
    eda = analyze_eda(file_path)
    anomalies = detect_anomalies(file_path)

    try:
        investigation = investigate_anomalies(
            file_path=file_path,
            limit=10,
            top_drivers=5,
        )
    except (ValueError, FileNotFoundError):
        investigation = {
            "available": False,
            "severity_counts": {},
            "records": [],
        }

    models: list[dict[str, Any]] = []
    if dataset_id is not None:
        try:
            from app.database import SessionLocal
            from app.models import ModelRun
            db = SessionLocal()
            try:
                runs = (
                    db.query(ModelRun)
                    .filter(ModelRun.dataset_id == dataset_id)
                    .order_by(ModelRun.created_at.desc())
                    .limit(5)
                    .all()
                )
                for run in runs:
                    models.append({
                        "model_id": run.model_id,
                        "model_name": run.model_name,
                        "problem_type": run.problem_type,
                        "target_column": run.target_column,
                        "metrics": run.metrics or {},
                        "feature_audit": run.feature_audit or {},
                        "created_at": run.created_at.isoformat() if run.created_at else None,
                    })
            finally:
                db.close()
        except Exception:
            models = []

    strongest = eda.get("strongest_correlation")
    missing = int(quality.get("total_missing_values", quality.get("missing_values", 0)) or 0)
    duplicates = int(quality.get("duplicate_rows", 0) or 0)
    anomaly_count = int(anomalies.get("anomalies", 0) or 0)
    anomaly_percentage = float(anomalies.get("anomaly_percentage", 0) or 0)

    findings = []
    if quality.get("quality_score") is not None:
        findings.append({
            "type": "quality",
            "title": "Dataset health",
            "value": float(quality["quality_score"]),
            "unit": "score",
            "detail": f"{missing} missing values and {duplicates} duplicate rows detected.",
        })
    if anomaly_count:
        findings.append({
            "type": "risk",
            "title": "Anomaly signal",
            "value": anomaly_count,
            "unit": "rows",
            "detail": f"{anomaly_percentage:.2f}% of rows were flagged by Isolation Forest; flags are not confirmed errors.",
        })
    if isinstance(strongest, dict) and strongest.get("column1") and strongest.get("column2"):
        findings.append({
            "type": "relationship",
            "title": "Strongest numeric relationship",
            "value": float(strongest.get("value", 0)),
            "unit": "correlation",
            "detail": f"{strongest['column1']} ↔ {strongest['column2']}.",
        })
    if models:
        latest = models[0]
        findings.append({
            "type": "model",
            "title": "Latest trained model",
            "value": latest["model_name"],
            "unit": latest["target_column"],
            "detail": f"{latest['problem_type']} model trained on {latest['target_column']}.",
        })

    return {
        "tool": "dataset_intelligence",
        "result": {
            "overview": {
                "rows": int(profile.get("rows", len(df))),
                "columns": int(profile.get("columns", len(df.columns))),
                "numeric_columns": eda.get("numeric_columns", []),
                "categorical_columns": eda.get("categorical_columns", []),
            },
            "quality": {
                "score": quality.get("quality_score"),
                "missing_values": missing,
                "duplicate_rows": duplicates,
            },
            "eda": {
                "strongest_correlation": strongest,
            },
            "anomalies": {
                "available": bool(anomalies.get("available", False)),
                "count": anomaly_count,
                "percentage": anomaly_percentage,
                "normal_rows": int(anomalies.get("normal_rows", 0) or 0),
            },
            "anomaly_investigation": {
                "severity_counts": investigation.get("severity_counts", {}),
                "top_records": investigation.get("records", [])[:10],
            },
            "models": models,
            "findings": findings,
            "grounding": {
                "source": "AegisAI verified local analysis",
                "llm_used_for_numbers": False,
            },
        },
    }
