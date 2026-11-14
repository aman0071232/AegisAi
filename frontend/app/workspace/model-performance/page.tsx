
"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  ArrowLeft,
  BarChart3,
  CheckCircle2,
  Database,
  Gauge,
  LineChart,
  RefreshCw,
  ShieldCheck,
  Target,
  TriangleAlert,
} from "lucide-react";
import styles from "./performance.module.css";
import { getAuthHeaders } from "@/lib/auth";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000";

type MetricValue = number | string | null | undefined;

type ErrorRecord = {
  test_position: number;
  record_index: string | number | null;
  actual: number;
  predicted: number;
  error: number;
  absolute_error: number;
  direction: string;
};

type RegressionErrorAnalysis = {
  total_records: number;
  mape: number | null;
  best_predictions: ErrorRecord[];
  worst_predictions: ErrorRecord[];
  error_distribution: Array<{
    bin_start: number;
    bin_end: number;
    count: number;
  }>;
  outlier_threshold: number | null;
  outlier_count: number;
  outliers: ErrorRecord[];
};

type PerformanceResponse = {
  dataset_id: number;
  dataset_name: string;
  status: string;
  performance_version: string;

  model: {
    model_id: string;
    model_name: string;
    problem_type: string;
    target_column: string;
    trained_at: string | null;
  };

  evaluation: {
    method: string;
    random_state: number;
    training_rows: number;
    testing_rows: number;
    stored_training_rows: number;
    stored_testing_rows: number;
  };

  metrics: Record<string, MetricValue>;

  prediction_analysis: {
    actual_vs_predicted: Array<{
      actual: number;
      predicted: number;
    }>;

    prediction_distribution: Array<{
      bin_start?: number;
      bin_end?: number;
      count: number;
    }>;

    error_records: ErrorRecord[];
    error_analysis?: RegressionErrorAnalysis | null;

    residual_summary: {
      mean_error: number | null;
      median_error: number | null;
      mean_absolute_error: number | null;
      minimum_error: number | null;
      maximum_error: number | null;
    } | null;

    classification: unknown;
    confusion_matrix: unknown;
  };

  feature_importance: Array<{
    feature: string;
    importance: number;
  }>;

  features: {
    usable_features: string[];
    numeric_features: string[];
    categorical_features: string[];
    audit: Record<string, unknown>;
  };

  notes: string[];
};

function formatNumber(
  value: number | string | null | undefined,
  digits = 2
): string {
  if (
    value === null ||
    value === undefined ||
    value === ""
  ) {
    return "—";
  }

  const number = Number(value);

  if (!Number.isFinite(number)) {
    return String(value);
  }

  return number.toLocaleString(undefined, {
    maximumFractionDigits: digits,
  });
}

function formatDate(value: string | null) {
  if (!value) {
    return "Unknown";
  }

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return value;
  }

  return date.toLocaleString(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

/* =========================================================
   CHART PATH GENERATOR
   Supports both actual and predicted values.
   Both lines use the same min/max scale.
   ========================================================= */

function buildLinePath(
  points: Array<{
    actual: number;
    predicted: number;
  }>,
  key: "actual" | "predicted",
  width: number,
  height: number,
  padding: number,
  minValue: number,
  maxValue: number
) {
  if (!points.length) {
    return "";
  }

  const range = maxValue - minValue || 1;

  return points
    .map((point, index) => {
      const x =
        padding +
        (index / Math.max(points.length - 1, 1)) *
          (width - padding * 2);

      const y =
        height -
        padding -
        ((point[key] - minValue) / range) *
          (height - padding * 2);

      return `${index === 0 ? "M" : "L"} ${x.toFixed(
        2
      )} ${y.toFixed(2)}`;
    })
    .join(" ");
}

export default function ModelPerformancePage() {
  const [datasetId, setDatasetId] =
    useState<number | null>(null);

  const [result, setResult] =
    useState<PerformanceResponse | null>(null);

  const [loading, setLoading] =
    useState(true);

  const [refreshing, setRefreshing] =
    useState(false);

  const [error, setError] =
    useState("");

  /* =========================================================
     GET DATASET ID FROM URL
     ========================================================= */

  useEffect(() => {
    const params = new URLSearchParams(
      window.location.search
    );

    const id = Number(params.get("id"));

    if (!Number.isFinite(id) || id <= 0) {
      setError(
        "A valid dataset id is required to open Model Performance."
      );

      setLoading(false);
      return;
    }

    setDatasetId(id);
  }, []);

  /* =========================================================
     LOAD MODEL PERFORMANCE
     ========================================================= */

  async function loadPerformance(
    id: number,
    refresh = false
  ) {
    try {
      if (refresh) {
        setRefreshing(true);
      } else {
        setLoading(true);
      }

      setError("");

      const response = await fetch(
        `${API_BASE}/datasets/${id}/ml/performance`,
        {
          headers: getAuthHeaders(),
          cache: "no-store",
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Unable to load model performance."
        );
      }

      setResult(data as PerformanceResponse);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to load model performance."
      );
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }

  useEffect(() => {
    if (datasetId) {
      loadPerformance(datasetId);
    }
  }, [datasetId]);

  /* =========================================================
     CHART DATA
     ========================================================= */

  const chartPoints = useMemo(
    () =>
      result?.prediction_analysis.actual_vs_predicted?.slice(
        0,
        100
      ) || [],
    [result]
  );

  // Use a shared scale for actual and predicted values.
  const chartRange = useMemo(() => {
    const values = chartPoints.flatMap((point) => [
      point.actual,
      point.predicted,
    ]);

    if (!values.length) {
      return {
        min: 0,
        max: 1,
      };
    }

    const min = Math.min(...values);
    const max = Math.max(...values);

    // Add a small visual margin around the data.
    const range = max - min || 1;
    const margin = range * 0.06;

    return {
      min: min - margin,
      max: max + margin,
    };
  }, [chartPoints]);

  const predictedPath = useMemo(
    () =>
      buildLinePath(
        chartPoints,
        "predicted",
        900,
        330,
        30,
        chartRange.min,
        chartRange.max
      ),
    [chartPoints, chartRange]
  );

  const actualPath = useMemo(
    () =>
      buildLinePath(
        chartPoints,
        "actual",
        900,
        330,
        30,
        chartRange.min,
        chartRange.max
      ),
    [chartPoints, chartRange]
  );

  /* =========================================================
     ERROR ANALYSIS
     ========================================================= */

  const topErrors = useMemo(
    () =>
      [
        ...(result?.prediction_analysis.error_records || []),
      ]
        .sort(
          (a, b) =>
            Math.abs(b.absolute_error) -
            Math.abs(a.absolute_error)
        )
        .slice(0, 8),
    [result]
  );

  /* =========================================================
     FEATURE IMPORTANCE
     ========================================================= */

  const maxImportance = useMemo(
    () =>
      Math.max(
        ...(result?.feature_importance || []).map(
          (item) => item.importance
        ),
        1
      ),
    [result]
  );

  /* =========================================================
     PREDICTION DISTRIBUTION
     ========================================================= */

  const maxDistribution = useMemo(
    () =>
      Math.max(
        ...(
          result?.prediction_analysis.prediction_distribution ||
          []
        ).map((item) => item.count),
        1
      ),
    [result]
  );

  /* =========================================================
     LOADING STATE
     ========================================================= */

  if (loading) {
    return (
      <main className={styles.loadingPage}>
        <div className={styles.loadingOrb}>
          <Activity size={30} />
        </div>

        <p>
          Loading Model Performance Lab...
        </p>

        <span>
          Reconstructing the verified evaluation set.
        </span>
      </main>
    );
  }

  /* =========================================================
     ERROR STATE
     ========================================================= */

  if (!result) {
    return (
      <main className={styles.errorPage}>
        <div className={styles.errorCard}>
          <TriangleAlert size={28} />

          <span>PERFORMANCE LAB</span>

          <h1>
            Unable to open model performance.
          </h1>

          <p>{error}</p>

          {datasetId && (
            <button
              className={styles.retryButton}
              onClick={() =>
                loadPerformance(datasetId, true)
              }
            >
              <RefreshCw size={16} />
              Try again
            </button>
          )}
        </div>
      </main>
    );
  }

  const metrics = result.metrics;

  const residual =
    result.prediction_analysis.residual_summary;

  const errorAnalysis =
    result.prediction_analysis.error_analysis ?? null;

  const errorDistributionMax = Math.max(
    ...(errorAnalysis?.error_distribution || []).map(
      (item) => item.count
    ),
    1
  );

  /* =========================================================
     MAIN PERFORMANCE PAGE
     ========================================================= */

  return (
    <main className={styles.page}>
      <div className={styles.backgroundGlow} />

      <div className={styles.shell}>
        {/* TOP BAR */}

        <header className={styles.topbar}>
          <button
            className={styles.backButton}
            onClick={() =>
              window.history.length > 1
                ? window.history.back()
                : window.location.assign(
                    `/workspace/model-governance?id=${result.dataset_id}`
                  )
            }
          >
            <ArrowLeft size={16} />
            Back
          </button>

          <div className={styles.topbarRight}>
            <div className={styles.statusBadge}>
              <span />
              Evaluation available
            </div>

            <button
              className={styles.refreshButton}
              onClick={() =>
                loadPerformance(result.dataset_id, true)
              }
              disabled={refreshing}
              aria-label="Refresh performance"
            >
              <RefreshCw
                size={16}
                className={
                  refreshing ? styles.spin : undefined
                }
              />
            </button>
          </div>
        </header>

        {/* HERO */}

        <section className={styles.hero}>
          <div className={styles.heroCopy}>
            <div className={styles.eyebrow}>
              <span>MODEL INTELLIGENCE</span>

              <i />

              <span>04 / PERFORMANCE LAB</span>
            </div>

            <h1>
              Measure what the
              <br />
              model{" "}
              <em>actually learned.</em>
            </h1>

            <p>
              AegisAI evaluates the saved model against a
              deterministic held-out test split, turning
              predictions into transparent performance,
              error, and residual intelligence.
            </p>
          </div>

          <div className={styles.heroPanel}>
            <div className={styles.heroIcon}>
              <Gauge size={24} />
            </div>

            <div>
              <span>ACTIVE MODEL</span>

              <strong>
                {result.model.model_name}
              </strong>

              <small>
                {result.model.problem_type}
                {" · "}
                target{" "}
                <b>{result.model.target_column}</b>
              </small>
            </div>
          </div>
        </section>

        {/* ERROR BANNER */}

        {error && (
          <div className={styles.errorBanner}>
            <TriangleAlert size={17} />
            {error}
          </div>
        )}

        {/* DATASET STRIP */}

        <section className={styles.datasetStrip}>
          <div className={styles.datasetIdentity}>
            <div className={styles.smallIcon}>
              <Database size={17} />
            </div>

            <div>
              <span>DATASET</span>

              <strong>{result.dataset_name}</strong>
            </div>
          </div>

          <div className={styles.stripStats}>
            <div>
              <span>TRAIN</span>

              <strong>
                {result.evaluation.training_rows.toLocaleString()}
              </strong>
            </div>

            <div>
              <span>TEST</span>

              <strong>
                {result.evaluation.testing_rows.toLocaleString()}
              </strong>
            </div>

            <div>
              <span>SEED</span>

              <strong>
                {result.evaluation.random_state}
              </strong>
            </div>

            <div>
              <span>TRAINED</span>

              <strong>
                {formatDate(result.model.trained_at)}
              </strong>
            </div>
          </div>
        </section>

        {/* 01 - VERIFIED METRICS */}

        <section className={styles.section}>
          <div className={styles.sectionHeading}>
            <div>
              <span className={styles.sectionEyebrow}>
                01 / VERIFIED METRICS
              </span>

              <h2>
                Performance at a glance.
              </h2>
            </div>

            <div className={styles.verified}>
              <ShieldCheck size={17} />
              Saved model · no retraining
            </div>
          </div>

          <div className={styles.metricGrid}>
            <article className={styles.metricCard}>
              <div className={styles.metricTop}>
                <span>R² SCORE</span>
                <Target size={17} />
              </div>

              <strong>
                {formatNumber(metrics.r2_score, 4)}
              </strong>

              <p>
                Variance explained by the regression
                model on the reconstructed test set.
              </p>
            </article>

            <article className={styles.metricCard}>
              <div className={styles.metricTop}>
                <span>MAE</span>
                <Activity size={17} />
              </div>

              <strong>
                {formatNumber(metrics.mae, 2)}
              </strong>

              <p>
                Average absolute difference between
                actual and predicted values.
              </p>
            </article>

            <article className={styles.metricCard}>
              <div className={styles.metricTop}>
                <span>RMSE</span>
                <BarChart3 size={17} />
              </div>

              <strong>
                {formatNumber(metrics.rmse, 2)}
              </strong>

              <p>
                Error measure that gives larger
                mistakes more weight.
              </p>
            </article>
          </div>
        </section>

        {/* 02 - ACTUAL VS PREDICTED */}

        <section className={styles.section}>
          <div className={styles.sectionHeading}>
            <div>
              <span className={styles.sectionEyebrow}>
                02 / PREDICTION BEHAVIOUR
              </span>

              <h2>
                Actual versus predicted.
              </h2>
            </div>

            <span className={styles.sectionMeta}>
              {chartPoints.length} plotted test records
            </span>
          </div>

          <div className={styles.chartCard}>
            <div className={styles.chartLegend}>
              <span>
                <i className={styles.predictedDot} />
                Predicted
              </span>

              <span>
                <i className={styles.actualDot} />
                Actual reference
              </span>
            </div>

            <div className={styles.lineChart}>
              <div className={styles.gridLines}>
                <i />
                <i />
                <i />
                <i />
                <i />
              </div>

              {chartPoints.length > 0 ? (
                <svg
                  viewBox="0 0 900 330"
                  preserveAspectRatio="none"
                  role="img"
                  aria-label="Actual versus predicted values across test records"
                >
                  {/* Actual reference line */}

                  <path
                    d={actualPath}
                    fill="none"
                    stroke="#aab8a4"
                    strokeWidth="2.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    vectorEffect="non-scaling-stroke"
                  />

                  {/* Predicted values line */}

                  <path
                    d={predictedPath}
                    fill="none"
                    stroke="#173b32"
                    strokeWidth="3"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    vectorEffect="non-scaling-stroke"
                  />
                </svg>
              ) : (
                <div className={styles.emptyTable}>
                  No prediction comparison data available.
                </div>
              )}
            </div>

            <div className={styles.chartFoot}>
              <span>
                Test-set sequence · first 100 records
              </span>

              <span>
                Both series use the same value scale.
              </span>
            </div>
          </div>
        </section>

        {/* 03 AND 04 - DISTRIBUTION AND RESIDUALS */}

        <section className={styles.twoColumn}>
          <div className={styles.section}>
            <div className={styles.sectionHeading}>
              <div>
                <span className={styles.sectionEyebrow}>
                  03 / DISTRIBUTION
                </span>

                <h2>Prediction spread.</h2>
              </div>
            </div>

            <div className={styles.distributionCard}>
              {(
                result.prediction_analysis.prediction_distribution ||
                []
              ).map((item, index) => (
                <div
                  className={styles.distributionRow}
                  key={`${item.bin_start}-${index}`}
                >
                  <span>
                    {item.bin_start !== undefined
                      ? `${formatNumber(
                          item.bin_start,
                          0
                        )}–${formatNumber(item.bin_end, 0)}`
                      : "Range"}
                  </span>

                  <div className={styles.barTrack}>
                    <div
                      className={styles.barFill}
                      style={{
                        width: `${
                          (item.count / maxDistribution) *
                          100
                        }%`,
                      }}
                    />
                  </div>

                  <strong>{item.count}</strong>
                </div>
              ))}

              {!result.prediction_analysis.prediction_distribution
                ?.length && (
                <div className={styles.emptyTable}>
                  No prediction distribution data available.
                </div>
              )}
            </div>
          </div>

          <div className={styles.section}>
            <div className={styles.sectionHeading}>
              <div>
                <span className={styles.sectionEyebrow}>
                  04 / RESIDUALS
                </span>

                <h2>Error behaviour.</h2>
              </div>
            </div>

            <div className={styles.residualCard}>
              <div>
                <span>MEAN ERROR</span>

                <strong>
                  {formatNumber(
                    residual?.mean_error ?? null,
                    2
                  )}
                </strong>
              </div>

              <div>
                <span>MEDIAN ERROR</span>

                <strong>
                  {formatNumber(
                    residual?.median_error ?? null,
                    2
                  )}
                </strong>
              </div>

              <div>
                <span>MIN ERROR</span>

                <strong>
                  {formatNumber(
                    residual?.minimum_error ?? null,
                    2
                  )}
                </strong>
              </div>

              <div>
                <span>MAX ERROR</span>

                <strong>
                  {formatNumber(
                    residual?.maximum_error ?? null,
                    2
                  )}
                </strong>
              </div>
            </div>
          </div>
        </section>

        {/* 05 - ERROR ANALYSIS */}

        <section className={styles.section}>
          <div className={styles.sectionHeading}>
            <div>
              <span className={styles.sectionEyebrow}>
                05 / REGRESSION ERROR INTELLIGENCE
              </span>

              <h2>Understand every prediction miss.</h2>
            </div>

            <span className={styles.sectionMeta}>
              {errorAnalysis
                ? `${errorAnalysis.total_records.toLocaleString()} evaluated records`
                : "Detailed error diagnostics"}
            </span>
          </div>

          {errorAnalysis ? (
            <>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))",
                  gap: "12px",
                  marginBottom: "18px",
                }}
              >
                {[
                  {
                    label: "MAPE",
                    value:
                      errorAnalysis.mape === null
                        ? "—"
                        : `${formatNumber(errorAnalysis.mape, 2)}%`,
                    note: "Average percentage error",
                  },
                  {
                    label: "TEST RECORDS",
                    value: errorAnalysis.total_records.toLocaleString(),
                    note: "Included in error analysis",
                  },
                  {
                    label: "HIGH-ERROR OUTLIERS",
                    value: errorAnalysis.outlier_count.toLocaleString(),
                    note: "Above the IQR threshold",
                  },
                  {
                    label: "OUTLIER THRESHOLD",
                    value: formatNumber(errorAnalysis.outlier_threshold, 2),
                    note: "Absolute error boundary",
                  },
                ].map((item) => (
                  <article
                    key={item.label}
                    style={{
                      minWidth: 0,
                      padding: "17px 18px",
                      border: "1px solid rgba(23, 59, 50, 0.12)",
                      borderRadius: "16px",
                      background: "rgba(255,255,255,0.62)",
                    }}
                  >
                    <span
                      style={{
                        display: "block",
                        color: "#68766c",
                        fontSize: "10px",
                        fontWeight: 800,
                        letterSpacing: "0.12em",
                      }}
                    >
                      {item.label}
                    </span>
                    <strong
                      style={{
                        display: "block",
                        margin: "9px 0 4px",
                        color: "#173b32",
                        fontSize: "clamp(21px, 3vw, 29px)",
                        lineHeight: 1.1,
                      }}
                    >
                      {item.value}
                    </strong>
                    <small style={{ color: "#7b857d", fontSize: "11px" }}>
                      {item.note}
                    </small>
                  </article>
                ))}
              </div>

              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 340px), 1fr))",
                  gap: "16px",
                  marginBottom: "18px",
                }}
              >
                <div className={styles.distributionCard}>
                  <div style={{ marginBottom: "15px" }}>
                    <span className={styles.sectionEyebrow}>ERROR PROFILE</span>
                    <h3 style={{ margin: "5px 0 0", color: "#173b32", fontSize: "18px" }}>
                      Absolute error distribution
                    </h3>
                  </div>

                  {errorAnalysis.error_distribution.length ? (
                    errorAnalysis.error_distribution.map((item, index) => (
                      <div
                        className={styles.distributionRow}
                        key={`${item.bin_start}-${item.bin_end}-${index}`}
                      >
                        <span>
                          {formatNumber(item.bin_start, 2)}–{formatNumber(item.bin_end, 2)}
                        </span>
                        <div className={styles.barTrack}>
                          <div
                            className={styles.barFill}
                            style={{
                              width: `${(item.count / errorDistributionMax) * 100}%`,
                            }}
                          />
                        </div>
                        <strong>{item.count}</strong>
                      </div>
                    ))
                  ) : (
                    <div className={styles.emptyTable}>
                      No error distribution data available.
                    </div>
                  )}
                </div>

                <div className={styles.distributionCard}>
                  <div style={{ marginBottom: "15px" }}>
                    <span className={styles.sectionEyebrow}>OUTLIER DETECTION</span>
                    <h3 style={{ margin: "5px 0 0", color: "#173b32", fontSize: "18px" }}>
                      Unusually large errors
                    </h3>
                  </div>
                  <p style={{ color: "#68766c", fontSize: "13px", lineHeight: 1.7, margin: 0 }}>
                    {errorAnalysis.outlier_count > 0
                      ? `${errorAnalysis.outlier_count.toLocaleString()} test predictions exceed the IQR-based absolute-error threshold of ${formatNumber(errorAnalysis.outlier_threshold, 2)}. These records deserve closer review.`
                      : "No predictions crossed the IQR-based high-error threshold in this evaluation."}
                  </p>
                  <div
                    style={{
                      display: "flex",
                      alignItems: "baseline",
                      gap: "8px",
                      marginTop: "20px",
                    }}
                  >
                    <strong style={{ color: "#173b32", fontSize: "34px" }}>
                      {errorAnalysis.outlier_count.toLocaleString()}
                    </strong>
                    <span style={{ color: "#7b857d", fontSize: "12px" }}>
                      flagged records
                    </span>
                  </div>
                </div>
              </div>

              {([
                { title: "Most accurate predictions", eyebrow: "LOWEST ABSOLUTE ERROR", rows: errorAnalysis.best_predictions },
                { title: "Largest prediction errors", eyebrow: "HIGHEST ABSOLUTE ERROR", rows: errorAnalysis.worst_predictions },
                { title: "High-error outliers", eyebrow: "IQR-FLAGGED RECORDS", rows: errorAnalysis.outliers },
              ] as const).map((group) => (
                <div className={styles.tableCard} key={group.eyebrow} style={{ marginBottom: "16px" }}>
                  <div style={{ padding: "18px 20px 12px" }}>
                    <span className={styles.sectionEyebrow}>{group.eyebrow}</span>
                    <h3 style={{ margin: "5px 0 0", color: "#173b32", fontSize: "18px" }}>
                      {group.title}
                    </h3>
                  </div>
                  <div className={styles.tableHead}>
                    <span>RECORD</span>
                    <span>ACTUAL</span>
                    <span>PREDICTED</span>
                    <span>ABS. ERROR</span>
                    <span>DIRECTION</span>
                  </div>
                  {group.rows.slice(0, 8).map((item) => (
                    <div
                      className={styles.tableRow}
                      key={`${group.eyebrow}-${item.test_position}-${item.record_index}`}
                    >
                      <strong>#{String(item.record_index ?? item.test_position)}</strong>
                      <span>{formatNumber(item.actual, 2)}</span>
                      <span>{formatNumber(item.predicted, 2)}</span>
                      <span>{formatNumber(item.absolute_error, 2)}</span>
                      <span
                        className={
                          item.direction === "over_prediction"
                            ? styles.over
                            : item.direction === "under_prediction"
                            ? styles.under
                            : styles.exact
                        }
                      >
                        {item.direction.replaceAll("_", " ")}
                      </span>
                    </div>
                  ))}
                  {!group.rows.length && (
                    <div className={styles.emptyTable}>
                      No records in this category.
                    </div>
                  )}
                </div>
              ))}
            </>
          ) : (
            <div className={styles.tableCard}>
              <div className={styles.tableHead}>
                <span>RECORD</span>
                <span>ACTUAL</span>
                <span>PREDICTED</span>
                <span>ERROR</span>
                <span>DIRECTION</span>
              </div>
              {topErrors.map((item) => (
                <div
                  className={styles.tableRow}
                  key={`${item.test_position}-${item.record_index}`}
                >
                  <strong>#{String(item.record_index)}</strong>
                  <span>{formatNumber(item.actual, 2)}</span>
                  <span>{formatNumber(item.predicted, 2)}</span>
                  <span>{formatNumber(item.error, 2)}</span>
                  <span
                    className={
                      item.direction === "over_prediction"
                        ? styles.over
                        : item.direction === "under_prediction"
                        ? styles.under
                        : styles.exact
                    }
                  >
                    {item.direction.replaceAll("_", " ")}
                  </span>
                </div>
              ))}
              {!topErrors.length && (
                <div className={styles.emptyTable}>
                  No error records were returned.
                </div>
              )}
            </div>
          )}
        </section>

        {/* 06 - MODEL DRIVERS */}

        <section className={styles.section}>
          <div className={styles.sectionHeading}>
            <div>
              <span className={styles.sectionEyebrow}>
                06 / MODEL DRIVERS
              </span>

              <h2>What enters the model?</h2>
            </div>

            <span className={styles.sectionMeta}>
              {result.features.usable_features.length} usable
              features
            </span>
          </div>

          <div className={styles.featureCard}>
            {result.feature_importance.length > 0 ? (
              result.feature_importance
                .slice(0, 10)
                .map((item, index) => (
                  <div
                    className={styles.featureRow}
                    key={item.feature}
                  >
                    <div className={styles.featureName}>
                      <span>
                        {String(index + 1).padStart(2, "0")}
                      </span>

                      <strong>{item.feature}</strong>
                    </div>

                    <div className={styles.featureTrack}>
                      <div
                        className={styles.featureFill}
                        style={{
                          width: `${
                            (item.importance / maxImportance) *
                            100
                          }%`,
                        }}
                      />
                    </div>

                    <b>
                      {formatNumber(item.importance, 4)}
                    </b>
                  </div>
                ))
            ) : (
              <div className={styles.noImportance}>
                <LineChart size={22} />

                <div>
                  <strong>
                    Native feature importance unavailable
                  </strong>

                  <p>
                    This saved model does not expose native
                    importance values. SHAP remains the
                    appropriate next layer for local
                    explanation.
                  </p>
                </div>
              </div>
            )}
          </div>
        </section>

        {/* VERIFICATION METHOD */}

        <section className={styles.methodCard}>
          <div className={styles.methodIcon}>
            <CheckCircle2 size={22} />
          </div>

          <div>
            <span>HOW THIS WAS VERIFIED</span>

            <h2>
              Deterministic evaluation, not a synthetic score.
            </h2>

            <p>
              AegisAI loaded the saved model artifact without
              retraining it and reproduced the test split using
              random state{" "}
              {result.evaluation.random_state}. The metrics
              shown above come from those actual predictions.
            </p>
          </div>

          <div className={styles.methodTag}>
            <ShieldCheck size={15} />
            Grounded
          </div>
        </section>

        {/* FOOTER */}

        <footer className={styles.footer}>
          <span>
            AegisAI · Autonomous Data Intelligence
          </span>

          <span>
            Model Performance · Verified Test Metrics ·
            Explainable ML
          </span>
        </footer>
      </div>
    </main>
  );
}
