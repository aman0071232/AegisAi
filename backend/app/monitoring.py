from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sklearn.model_selection import train_test_split

from app.database import SessionLocal
from app.models import Dataset, ModelRun, MonitoringRun, User
from app.auth import get_current_user
from app.dataset_storage import local_dataset_path


router = APIRouter(
    prefix="/datasets",
    tags=["Model Monitoring"],
)


# ============================================================
# HELPERS
# ============================================================


def _load_dataset(file_path: str, user_id: int) -> pd.DataFrame:
    """Read both private cloud datasets and existing local uploads."""
    with local_dataset_path(file_path, user_id) as path:
        extension = Path(path).suffix.lower()

        if extension == ".csv":
            return pd.read_csv(path)

        if extension in {".xlsx", ".xls"}:
            return pd.read_excel(path)

        raise ValueError(
            "Unsupported dataset format. "
            "Only CSV and Excel files are supported."
        )


def _clean_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)

        if not math.isfinite(number):
            return None

        return number

    except (TypeError, ValueError):
        return None


def _percent_change(
    baseline: float,
    current: float,
) -> float:
    denominator = max(abs(baseline), 1e-9)

    return float(
        abs(current - baseline)
        / denominator
        * 100.0
    )


def _psi(
    baseline: pd.Series,
    current: pd.Series,
    bins: int = 10,
) -> float:
    """
    Population Stability Index for numeric distributions.

    PSI interpretation used by this dashboard:

        < 0.10  -> low
        < 0.25  -> moderate
        >= 0.25 -> high

    Small epsilon values prevent division by zero.
    """

    baseline = _clean_numeric(baseline)
    current = _clean_numeric(current)

    if len(baseline) < 10 or len(current) < 10:
        return 0.0

    combined = pd.concat(
        [baseline, current],
        ignore_index=True,
    )

    if combined.nunique() < 2:
        return 0.0

    try:
        edges = np.unique(
            np.quantile(
                combined,
                np.linspace(0, 1, bins + 1),
            )
        )

        if len(edges) < 3:
            return 0.0

        baseline_hist, _ = np.histogram(
            baseline,
            bins=edges,
        )

        current_hist, _ = np.histogram(
            current,
            bins=edges,
        )

        baseline_ratio = (
            baseline_hist.astype(float)
            / max(len(baseline), 1)
        )

        current_ratio = (
            current_hist.astype(float)
            / max(len(current), 1)
        )

        epsilon = 1e-6

        baseline_ratio = np.clip(
            baseline_ratio,
            epsilon,
            None,
        )

        current_ratio = np.clip(
            current_ratio,
            epsilon,
            None,
        )

        psi_values = (
            current_ratio
            - baseline_ratio
        ) * np.log(
            current_ratio
            / baseline_ratio
        )

        return float(
            np.sum(psi_values)
        )

    except Exception:
        return 0.0


def _categorical_drift(
    baseline: pd.Series,
    current: pd.Series,
) -> float:
    """
    Total variation distance between
    categorical distributions.

    Range:

        0 -> identical
        1 -> completely different
    """

    baseline = (
        baseline
        .fillna("__MISSING__")
        .astype(str)
    )

    current = (
        current
        .fillna("__MISSING__")
        .astype(str)
    )

    categories = set(
        baseline.unique()
    ).union(
        set(current.unique())
    )

    if not categories:
        return 0.0

    baseline_counts = (
        baseline.value_counts(
            normalize=True
        )
    )

    current_counts = (
        current.value_counts(
            normalize=True
        )
    )

    distance = 0.0

    for category in categories:
        baseline_probability = float(
            baseline_counts.get(
                category,
                0.0,
            )
        )

        current_probability = float(
            current_counts.get(
                category,
                0.0,
            )
        )

        distance += abs(
            baseline_probability
            - current_probability
        )

    return float(
        distance / 2.0
    )


def _severity_from_score(
    score: float,
) -> str:

    if score >= 0.25:
        return "high"

    if score >= 0.10:
        return "moderate"

    return "low"


def _severity_rank(
    severity: str,
) -> int:

    return {
        "high": 3,
        "moderate": 2,
        "low": 1,
    }.get(
        severity,
        0,
    )


def _build_reference_split(
    df: pd.DataFrame,
    training_rows: int,
    testing_rows: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Reconstruct the deterministic 80/20-style training split
    used by AegisAI's ML engine.

    The ML engine uses:

        random_state=42

    The split is reconstructed only for monitoring because
    the current ModelRun schema stores row counts rather than
    the original row indices.

    If the requested sizes cannot be reconstructed exactly,
    the function falls back to a deterministic 80/20 split.
    """

    if len(df) < 20:
        raise ValueError(
            "At least 20 rows are required for monitoring."
        )

    expected_total = (
        training_rows
        + testing_rows
    )

    working = df.copy()

    if expected_total == len(working):
        test_size = (
            testing_rows
            / expected_total
        )
    else:
        test_size = 0.20

    indices = np.arange(
        len(working)
    )

    train_indices, test_indices = (
        train_test_split(
            indices,
            test_size=test_size,
            random_state=42,
        )
    )

    baseline = working.iloc[
        train_indices
    ].copy()

    current = working.copy()

    return baseline, current


def _feature_drift(
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    column: str,
) -> dict[str, Any]:

    baseline_series = baseline[column]
    current_series = current[column]

    numeric = (
        pd.api.types.is_numeric_dtype(
            baseline_series
        )
        and pd.api.types.is_numeric_dtype(
            current_series
        )
    )

    if numeric:

        baseline_numeric = _clean_numeric(
            baseline_series
        )

        current_numeric = _clean_numeric(
            current_series
        )

        if (
            len(baseline_numeric) == 0
            or len(current_numeric) == 0
        ):
            return {
                "feature": column,
                "type": "numeric",
                "drift_score": 0.0,
                "severity": "low",
                "baseline_mean": None,
                "current_mean": None,
                "mean_change_percent": None,
                "baseline_missing_percent": round(
                    float(
                        baseline_series.isna().mean()
                        * 100
                    ),
                    2,
                ),
                "current_missing_percent": round(
                    float(
                        current_series.isna().mean()
                        * 100
                    ),
                    2,
                ),
            }

        baseline_mean = float(
            baseline_numeric.mean()
        )

        current_mean = float(
            current_numeric.mean()
        )

        baseline_median = float(
            baseline_numeric.median()
        )

        current_median = float(
            current_numeric.median()
        )

        psi = _psi(
            baseline_numeric,
            current_numeric,
        )

        mean_change = _percent_change(
            baseline_mean,
            current_mean,
        )

        return {
            "feature": column,
            "type": "numeric",
            "drift_score": round(
                psi,
                4,
            ),
            "psi": round(
                psi,
                4,
            ),
            "severity": _severity_from_score(
                psi
            ),
            "baseline_mean": round(
                baseline_mean,
                4,
            ),
            "current_mean": round(
                current_mean,
                4,
            ),
            "baseline_median": round(
                baseline_median,
                4,
            ),
            "current_median": round(
                current_median,
                4,
            ),
            "mean_change_percent": round(
                mean_change,
                2,
            ),
            "baseline_missing_percent": round(
                float(
                    baseline_series.isna().mean()
                    * 100
                ),
                2,
            ),
            "current_missing_percent": round(
                float(
                    current_series.isna().mean()
                    * 100
                ),
                2,
            ),
        }

    drift = _categorical_drift(
        baseline_series,
        current_series,
    )

    baseline_top = (
        baseline_series
        .fillna("__MISSING__")
        .astype(str)
        .value_counts()
        .head(5)
        .to_dict()
    )

    current_top = (
        current_series
        .fillna("__MISSING__")
        .astype(str)
        .value_counts()
        .head(5)
        .to_dict()
    )

    return {
        "feature": column,
        "type": "categorical",
        "drift_score": round(
            drift,
            4,
        ),
        "categorical_distance": round(
            drift,
            4,
        ),
        "severity": _severity_from_score(
            drift
        ),
        "baseline_unique": int(
            baseline_series.nunique(
                dropna=False
            )
        ),
        "current_unique": int(
            current_series.nunique(
                dropna=False
            )
        ),
        "baseline_top_values": {
            str(key): int(value)
            for key, value
            in baseline_top.items()
        },
        "current_top_values": {
            str(key): int(value)
            for key, value
            in current_top.items()
        },
        "baseline_missing_percent": round(
            float(
                baseline_series.isna().mean()
                * 100
            ),
            2,
        ),
        "current_missing_percent": round(
            float(
                current_series.isna().mean()
                * 100
            ),
            2,
        ),
    }


# ============================================================
# MODEL MONITORING ENDPOINT
# ============================================================


@router.get(
    "/{dataset_id}/ml/monitoring"
)
def get_model_monitoring(
    dataset_id: int,
    model_id: str | None = None,
    current_user: User = Depends(get_current_user),
):
    """
    Return grounded model-monitoring and data-drift metrics.

    The monitoring baseline is reconstructed from the same
    deterministic train/test split configuration used by the
    current AegisAI ML engine.

    This is a development-stage monitoring view.

    It does not claim that the current uploaded dataset is
    production inference traffic.
    """

    db = SessionLocal()

    try:

        dataset = (
            db.query(Dataset)
            .filter(
                Dataset.id == dataset_id,
                Dataset.user_id == current_user.id,
            )
            .first()
        )

        if not dataset:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found.",
            )

        runs_query = (
            db.query(ModelRun)
            .filter(
                ModelRun.dataset_id
                == dataset_id
            )
            .order_by(
                ModelRun.created_at.desc()
            )
        )

        if model_id:
            runs_query = runs_query.filter(
                ModelRun.model_id
                == model_id
            )

        selected_model = (
            runs_query.first()
        )

        if not selected_model:
            raise HTTPException(
                status_code=404,
                detail=(
                    "No trained model was found "
                    "for this dataset."
                ),
            )

        try:
            df = _load_dataset(
                dataset.file_path,
                current_user.id,
            )

        except HTTPException:
            raise

        except Exception as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

        if len(df) < 20:
            raise HTTPException(
                status_code=400,
                detail=(
                    "At least 20 rows are required "
                    "for model monitoring."
                ),
            )

        try:
            baseline, current = (
                _build_reference_split(
                    df,
                    selected_model.training_rows,
                    selected_model.testing_rows,
                )
            )

        except Exception as error:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Unable to reconstruct the "
                    f"monitoring baseline: {str(error)}"
                ),
            ) from error

        feature_audit = (
            selected_model.feature_audit
            or {}
        )

        usable_features = (
            feature_audit.get(
                "usable_features",
                [],
            )
        )

        transformed_features = [
            item.get("name")
            for item in feature_audit.get(
                "features",
                []
            )
            if isinstance(item, dict)
            and item.get("status")
            == "transformed"
            and item.get("name")
        ]

        candidate_features = []

        for feature in (
            usable_features
            + transformed_features
        ):

            if isinstance(
                feature,
                str,
            ):
                candidate_features.append(
                    feature
                )

        # Keep only original dataset columns.
        features = [
            feature
            for feature
            in dict.fromkeys(
                candidate_features
            )
            if feature in df.columns
        ]

        # If feature audit is incomplete,
        # fall back to numeric/categorical columns.
        if not features:

            features = [
                str(column)
                for column in df.columns
                if str(column)
                != selected_model.target_column
            ]

        drift_results = []

        for feature in features:

            try:
                result = _feature_drift(
                    baseline,
                    current,
                    feature,
                )

                drift_results.append(
                    result
                )

            except Exception:
                continue

        drift_results.sort(
            key=lambda item: (
                -_severity_rank(
                    item.get(
                        "severity",
                        "low",
                    )
                ),
                -float(
                    item.get(
                        "drift_score",
                        0.0,
                    )
                    or 0.0
                ),
            )
        )

        high_count = sum(
            item.get("severity")
            == "high"
            for item
            in drift_results
        )

        moderate_count = sum(
            item.get("severity")
            == "moderate"
            for item
            in drift_results
        )

        low_count = sum(
            item.get("severity")
            == "low"
            for item
            in drift_results
        )

        drift_scores = [
            float(
                item.get(
                    "drift_score",
                    0.0,
                )
                or 0.0
            )
            for item
            in drift_results
        ]

        overall_drift = (
            float(
                np.mean(
                    drift_scores
                )
            )
            if drift_scores
            else 0.0
        )

        max_drift = (
            max(drift_scores)
            if drift_scores
            else 0.0
        )

        overall_severity = (
            "high"
            if high_count > 0
            else (
                "moderate"
                if moderate_count > 0
                else "low"
            )
        )

        if high_count > 0:
            monitoring_status = "REVIEW REQUIRED"

        elif moderate_count > 0:
            monitoring_status = "WATCH"

        else:
            monitoring_status = "STABLE"

        top_drift = drift_results[:8]

        return {
            "dataset_id": dataset_id,
            "dataset_name": dataset.name,
            "status": "available",
            "monitoring_version": "1.0",
            "model": {
                "model_id": selected_model.model_id,
                "model_name": selected_model.model_name,
                "problem_type": selected_model.problem_type,
                "target_column": selected_model.target_column,
                "training_rows": selected_model.training_rows,
                "testing_rows": selected_model.testing_rows,
                "trained_at": (
                    selected_model.created_at.isoformat()
                    if selected_model.created_at
                    else None
                ),
            },
            "baseline": {
                "type": (
                    "reconstructed_training_split"
                ),
                "rows": int(
                    len(baseline)
                ),
                "method": (
                    "train_test_split"
                ),
                "random_state": 42,
            },
            "current": {
                "type": "current_dataset",
                "rows": int(
                    len(current)
                ),
            },
            "summary": {
                "monitoring_status": (
                    monitoring_status
                ),
                "overall_drift_score": round(
                    overall_drift,
                    4,
                ),
                "maximum_feature_drift": round(
                    max_drift,
                    4,
                ),
                "features_checked": len(
                    drift_results
                ),
                "high_drift_features": (
                    high_count
                ),
                "moderate_drift_features": (
                    moderate_count
                ),
                "low_drift_features": (
                    low_count
                ),
            },
            "thresholds": {
                "low": "< 0.10",
                "moderate": "0.10 - 0.25",
                "high": ">= 0.25",
                "numeric_method": "PSI",
                "categorical_method": (
                    "Total Variation Distance"
                ),
            },
            "features": drift_results,
            "top_drift_features": top_drift,
            "notes": [
                (
                    "Drift is calculated from the actual "
                    "dataset values."
                ),
                (
                    "Numeric features use Population "
                    "Stability Index (PSI)."
                ),
                (
                    "Categorical features use total "
                    "variation distance."
                ),
                (
                    "The current development baseline "
                    "is reconstructed from the saved "
                    "training row count and random_state=42."
                ),
                (
                    "This dashboard does not represent "
                    "live production inference traffic."
                ),
            ],
        }

    finally:
        db.close()


# ============================================================
# MONITORING HISTORY ENDPOINTS
# ============================================================


@router.post("/{dataset_id}/ml/monitoring/run")
def create_model_monitoring_run(
    dataset_id: int,
    model_id: str | None = None,
    current_user: User = Depends(get_current_user),
):
    """
    Calculate monitoring metrics and persist this execution
    as a historical monitoring snapshot.

    The existing GET endpoint remains read-only.
    """

    # Reuse the existing calculation so PSI, thresholds,
    # feature selection, and response structure stay consistent.
    monitoring_result = get_model_monitoring(
        dataset_id=dataset_id,
        model_id=model_id,
        current_user=current_user,
    )

    summary = monitoring_result.get("summary", {})
    model = monitoring_result.get("model", {})

    db = SessionLocal()

    try:
        monitoring_run = MonitoringRun(
            dataset_id=dataset_id,
            model_id=model.get("model_id"),
            model_name=model.get("model_name"),
            target_column=model.get("target_column"),
            overall_drift_score=_safe_float(
                summary.get("overall_drift_score")
            ),
            max_feature_drift=_safe_float(
                summary.get("maximum_feature_drift")
            ),
            features_checked=int(
                summary.get("features_checked") or 0
            ),
            drifted_features=int(
                summary.get("high_drift_features") or 0
            ) + int(
                summary.get("moderate_drift_features") or 0
            ),
            results=monitoring_result,
        )

        db.add(monitoring_run)
        db.commit()
        db.refresh(monitoring_run)

        response = dict(monitoring_result)
        response["monitoring_run"] = {
            "id": monitoring_run.id,
            "created_at": (
                monitoring_run.created_at.isoformat()
                if monitoring_run.created_at
                else None
            ),
            "saved": True,
        }

        return response

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


@router.get("/{dataset_id}/ml/monitoring/history")
def get_model_monitoring_history(
    dataset_id: int,
    model_id: str | None = None,
    current_user: User = Depends(get_current_user),
):
    """
    Return saved monitoring runs for a dataset.

    Trend is calculated against the previous saved run
    for the same model:
      - improving: drift score decreased
      - worsening: drift score increased
      - stable: change is within the stability tolerance
      - first_run: no earlier run exists for that model
    """

    db = SessionLocal()

    try:
        dataset = (
            db.query(Dataset)
            .filter(
                Dataset.id == dataset_id,
                Dataset.user_id == current_user.id,
            )
            .first()
        )

        if not dataset:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found.",
            )

        runs_query = (
            db.query(MonitoringRun)
            .filter(MonitoringRun.dataset_id == dataset_id)
        )

        if model_id:
            runs_query = runs_query.filter(
                MonitoringRun.model_id == model_id
            )

        # Read in chronological order to calculate each trend.
        chronological_runs = (
            runs_query
            .order_by(
                MonitoringRun.created_at.asc(),
                MonitoringRun.id.asc(),
            )
            .all()
        )

        previous_by_model: dict[str | None, float] = {}
        history_by_id: dict[int, dict[str, Any]] = {}

        # A small tolerance avoids treating insignificant
        # rounding-level changes as meaningful drift movement.
        stability_tolerance = 0.005

        for run in chronological_runs:
            previous_score = previous_by_model.get(run.model_id)
            current_score = run.overall_drift_score

            if previous_score is None or current_score is None:
                trend = "first_run"
                drift_change = None
            else:
                drift_change = round(
                    float(current_score - previous_score),
                    4,
                )

                if drift_change < -stability_tolerance:
                    trend = "improving"
                elif drift_change > stability_tolerance:
                    trend = "worsening"
                else:
                    trend = "stable"

            history_by_id[run.id] = {
                "id": run.id,
                "dataset_id": run.dataset_id,
                "model_id": run.model_id,
                "model_name": run.model_name,
                "target_column": run.target_column,
                "overall_drift_score": run.overall_drift_score,
                "max_feature_drift": run.max_feature_drift,
                "features_checked": run.features_checked,
                "drifted_features": run.drifted_features,
                "drift_change": drift_change,
                "trend": trend,
                "created_at": (
                    run.created_at.isoformat()
                    if run.created_at
                    else None
                ),
            }

            if current_score is not None:
                previous_by_model[run.model_id] = float(current_score)

        # Present newest monitoring run first.
        history = [
            history_by_id[run.id]
            for run in reversed(chronological_runs)
        ]

        return {
            "dataset_id": dataset_id,
            "dataset_name": dataset.name,
            "total_runs": len(history),
            "stability_tolerance": stability_tolerance,
            "runs": history,
        }

    finally:
        db.close()


@router.get(
    "/{dataset_id}/ml/monitoring/history/{run_id}"
)
def get_model_monitoring_history_detail(
    dataset_id: int,
    run_id: int,
    current_user: User = Depends(get_current_user),
):
    """
    Return the complete saved result for one historical
    monitoring run, along with its comparison to the
    previous run for the same model.
    """

    db = SessionLocal()

    try:
        dataset = (
            db.query(Dataset)
            .filter(
                Dataset.id == dataset_id,
                Dataset.user_id == current_user.id,
            )
            .first()
        )

        if not dataset:
            raise HTTPException(
                status_code=404,
                detail="Dataset not found.",
            )

        monitoring_run = (
            db.query(MonitoringRun)
            .filter(
                MonitoringRun.id == run_id,
                MonitoringRun.dataset_id == dataset_id,
            )
            .first()
        )

        if not monitoring_run:
            raise HTTPException(
                status_code=404,
                detail="Monitoring history run not found.",
            )

        previous_run_query = (
            db.query(MonitoringRun)
            .filter(
                MonitoringRun.dataset_id == dataset_id,
                MonitoringRun.model_id == monitoring_run.model_id,
                MonitoringRun.created_at < monitoring_run.created_at,
            )
        )

        previous_run = (
            previous_run_query
            .order_by(
                MonitoringRun.created_at.desc(),
                MonitoringRun.id.desc(),
            )
            .first()
        )

        current_score = monitoring_run.overall_drift_score
        previous_score = (
            previous_run.overall_drift_score
            if previous_run
            else None
        )

        stability_tolerance = 0.005

        if current_score is None or previous_score is None:
            trend = "first_run"
            drift_change = None
        else:
            drift_change = round(
                float(current_score - previous_score),
                4,
            )

            if drift_change < -stability_tolerance:
                trend = "improving"
            elif drift_change > stability_tolerance:
                trend = "worsening"
            else:
                trend = "stable"

        return {
            "id": monitoring_run.id,
            "dataset_id": monitoring_run.dataset_id,
            "dataset_name": dataset.name,
            "model_id": monitoring_run.model_id,
            "model_name": monitoring_run.model_name,
            "target_column": monitoring_run.target_column,
            "overall_drift_score": monitoring_run.overall_drift_score,
            "max_feature_drift": monitoring_run.max_feature_drift,
            "features_checked": monitoring_run.features_checked,
            "drifted_features": monitoring_run.drifted_features,
            "created_at": (
                monitoring_run.created_at.isoformat()
                if monitoring_run.created_at
                else None
            ),
            "comparison": {
                "previous_run_id": (
                    previous_run.id if previous_run else None
                ),
                "previous_drift_score": previous_score,
                "drift_change": drift_change,
                "trend": trend,
                "stability_tolerance": stability_tolerance,
            },
            "results": monitoring_run.results or {},
        }

    finally:
        db.close()
