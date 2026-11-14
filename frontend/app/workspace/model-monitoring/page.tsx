"use client";

import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  BarChart3,
  CheckCircle2,
  ChevronRight,
  Clock3,
  Database,
  Gauge,
  History,
  Minus,
  RefreshCw,
  Save,
  ShieldCheck,
  TrendingDown,
  TrendingUp,
  TriangleAlert,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { getAuthHeaders } from "@/lib/auth";
import styles from "./monitoring.module.css";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type FeatureDrift = {
  feature: string;
  type: string;
  drift_score: number;
  categorical_distance?: number;
  psi?: number;
  severity: "low" | "moderate" | "high";
  baseline_unique?: number;
  current_unique?: number;
  baseline_missing_percent?: number;
  current_missing_percent?: number;
  baseline_top_values?: Array<{
    value?: string;
    count?: number;
    percentage?: number;
  }>;
  current_top_values?: Array<{
    value?: string;
    count?: number;
    percentage?: number;
  }>;
};

type MonitoringHistoryItem = {
  id: number;
  dataset_id: number;
  model_id: string | null;
  model_name: string | null;
  target_column: string | null;
  overall_drift_score: number | null;
  max_feature_drift: number | null;
  features_checked: number;
  drifted_features: number;
  drift_change: number | null;
  trend: "improving" | "stable" | "worsening" | "first_run";
  created_at: string | null;
};

type MonitoringHistoryResponse = {
  dataset_id: number;
  dataset_name: string;
  total_runs: number;
  stability_tolerance: number;
  runs: MonitoringHistoryItem[];
};

type MonitoringHistoryDetail = {
  id: number;
  model_name: string | null;
  overall_drift_score: number | null;
  max_feature_drift: number | null;
  created_at: string | null;
  comparison: {
    previous_run_id: number | null;
    previous_drift_score: number | null;
    drift_change: number | null;
    trend: "improving" | "stable" | "worsening" | "first_run";
    stability_tolerance: number;
  };
  results: MonitoringResponse;
};

type MonitoringResponse = {
  dataset_id: number;
  dataset_name: string;
  status: string;
  monitoring_version: string;
  model: {
    model_id: string;
    model_name: string;
    problem_type: string;
    target_column: string;
    training_rows: number;
    testing_rows: number;
    trained_at: string;
  };
  baseline: {
    type: string;
    rows: number;
    method: string;
    random_state: number;
  };
  current: {
    type: string;
    rows: number;
  };
  summary: {
    monitoring_status: string;
    overall_drift_score: number;
    maximum_feature_drift: number;
    features_checked: number;
    high_drift_features: number;
    moderate_drift_features: number;
    low_drift_features: number;
  };
  thresholds: {
    low: string;
    moderate: string;
    high: string;
    numeric_method: string;
    categorical_method: string;
  };
  features: FeatureDrift[];
  top_drift_features: FeatureDrift[];
  notes: string[];
  monitoring_run?: {
    id: number;
    created_at: string | null;
    saved: boolean;
  };
};

function formatNumber(value: number, digits = 3) {
  if (!Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

function formatDate(value: string) {
  if (!value) return "—";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return value;
  }

  return date.toLocaleString("en-IN", {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

function severityLabel(severity: string) {
  if (severity === "high") return "High";
  if (severity === "moderate") return "Moderate";
  return "Low";
}

function severityClass(
  severity: string,
  styles: Record<string, string>
) {
  if (severity === "high") return styles.high;
  if (severity === "moderate") return styles.moderate;
  return styles.low;
}

function statusClass(
  status: string,
  styles: Record<string, string>
) {
  const normalized = status.toLowerCase();

  if (normalized === "healthy" || normalized === "stable") {
    return styles.statusHealthy;
  }

  if (normalized === "watch") {
    return styles.statusWatch;
  }

  if (
    normalized === "alert" ||
    normalized === "warning" ||
    normalized === "critical"
  ) {
    return styles.statusAlert;
  }

  return styles.statusNeutral;
}

export default function ModelMonitoringPage() {
  const [datasetId, setDatasetId] = useState<number | null>(null);
  const [data, setData] = useState<MonitoringResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState<MonitoringHistoryResponse | null>(null);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [savingRun, setSavingRun] = useState(false);
  const [historyError, setHistoryError] = useState("");
  const [selectedRun, setSelectedRun] = useState<MonitoringHistoryDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const id = Number(params.get("id"));

    if (!Number.isFinite(id) || id <= 0) {
      setError("A valid dataset ID is required.");
      setLoading(false);
      return;
    }

    setDatasetId(id);
  }, []);

  async function loadMonitoring(id: number, isRefresh = false) {
    try {
      if (isRefresh) {
        setRefreshing(true);
      } else {
        setLoading(true);
      }

      setError("");

      const response = await fetch(
        `${API_BASE}/datasets/${id}/ml/monitoring`,
        {
          cache: "no-store",
          headers: getAuthHeaders(),
        }
      );

      if (!response.ok) {
        let detail = "Unable to load model monitoring.";

        try {
          const payload = await response.json();
          detail =
            payload?.detail ||
            payload?.message ||
            detail;
        } catch {
          // Keep fallback message.
        }

        throw new Error(detail);
      }

      const payload: MonitoringResponse = await response.json();
      setData(payload);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to load model monitoring."
      );
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }

  useEffect(() => {
    if (datasetId !== null) {
      loadMonitoring(datasetId);
    }
  }, [datasetId]);

  async function loadMonitoringHistory(id: number) {
    try {
      setHistoryLoading(true);
      setHistoryError("");

      const response = await fetch(
        `${API_BASE}/datasets/${id}/ml/monitoring/history`,
        {
          cache: "no-store",
          headers: getAuthHeaders(),
        }
      );

      if (!response.ok) {
        const payload = await response.json().catch(() => null);
        throw new Error(
          payload?.detail || "Unable to load monitoring history."
        );
      }

      const payload: MonitoringHistoryResponse = await response.json();
      setHistory(payload);
    } catch (err) {
      setHistoryError(
        err instanceof Error
          ? err.message
          : "Unable to load monitoring history."
      );
    } finally {
      setHistoryLoading(false);
    }
  }

  async function saveMonitoringRun() {
    if (!data) return;

    try {
      setSavingRun(true);
      setHistoryError("");

      const response = await fetch(
        `${API_BASE}/datasets/${data.dataset_id}/ml/monitoring/run?model_id=${encodeURIComponent(data.model.model_id)}`,
        {
          method: "POST",
          cache: "no-store",
          headers: getAuthHeaders(),
        }
      );

      if (!response.ok) {
        const payload = await response.json().catch(() => null);
        throw new Error(
          payload?.detail || "Unable to save monitoring run."
        );
      }

      const payload: MonitoringResponse = await response.json();
      setData(payload);
      await loadMonitoringHistory(data.dataset_id);
    } catch (err) {
      setHistoryError(
        err instanceof Error
          ? err.message
          : "Unable to save monitoring run."
      );
    } finally {
      setSavingRun(false);
    }
  }

  async function openHistoricalRun(runId: number) {
    if (!datasetId) return;

    try {
      setDetailLoading(true);
      setHistoryError("");

      const response = await fetch(
        `${API_BASE}/datasets/${datasetId}/ml/monitoring/history/${runId}`,
        {
          cache: "no-store",
          headers: getAuthHeaders(),
        }
      );

      if (!response.ok) {
        const payload = await response.json().catch(() => null);
        throw new Error(
          payload?.detail || "Unable to load this monitoring run."
        );
      }

      const payload: MonitoringHistoryDetail = await response.json();
      setSelectedRun(payload);
    } catch (err) {
      setHistoryError(
        err instanceof Error
          ? err.message
          : "Unable to load this monitoring run."
      );
    } finally {
      setDetailLoading(false);
    }
  }

  useEffect(() => {
    if (datasetId !== null && data) {
      loadMonitoringHistory(datasetId);
    }
  }, [datasetId, data]);

  const sortedFeatures = useMemo(() => {
    if (!data?.features) return [];

    return [...data.features].sort(
      (a, b) => b.drift_score - a.drift_score
    );
  }, [data]);

  const strongestFeature = sortedFeatures[0];

  if (loading) {
    return (
      <main className={styles.page}>
        <div className={styles.shell}>
          <div className={styles.loadingCard}>
            <div className={styles.loadingIcon}>
              <Activity size={22} />
            </div>

            <div>
              <p className={styles.loadingTitle}>
                Running model monitoring
              </p>
              <p className={styles.loadingText}>
                Comparing the reconstructed training baseline
                against the current dataset.
              </p>
            </div>
          </div>
        </div>
      </main>
    );
  }

  if (error || !data) {
    return (
      <main className={styles.page}>
        <div className={styles.shell}>
          <button
            className={styles.backButton}
            onClick={() => {
              if (datasetId) {
                window.location.href = `/workspace/model-registry?id=${datasetId}`;
              } else {
                window.history.back();
              }
            }}
          >
            <ArrowLeft size={17} />
            Back to Model Registry
          </button>

          <div className={styles.errorCard}>
            <div className={styles.errorIcon}>
              <TriangleAlert size={23} />
            </div>

            <div>
              <h2>Monitoring could not be loaded</h2>
              <p>{error || "No monitoring data was returned."}</p>
            </div>

            {datasetId && (
              <button
                className={styles.retryButton}
                onClick={() => loadMonitoring(datasetId)}
              >
                <RefreshCw size={16} />
                Retry
              </button>
            )}
          </div>
        </div>
      </main>
    );
  }

  const summary = data.summary;

  return (
    <main className={styles.page}>
      <div className={styles.shell}>
        <header className={styles.header}>
          <div className={styles.headerTop}>
            <button
              className={styles.backButton}
              onClick={() => {
                window.location.href = `/workspace/model-registry?id=${data.dataset_id}`;
              }}
            >
              <ArrowLeft size={17} />
              Model Registry
            </button>

            <button
              className={styles.refreshButton}
              onClick={() => loadMonitoring(data.dataset_id, true)}
              disabled={refreshing}
            >
              <RefreshCw
                size={16}
                className={refreshing ? styles.spin : ""}
              />
              {refreshing ? "Refreshing..." : "Refresh"}
            </button>
          </div>

          <div className={styles.titleRow}>
            <div>
              <div className={styles.eyebrow}>
                <span className={styles.eyebrowDot} />
                Model Intelligence
              </div>

              <h1>Model Monitoring</h1>

              <p className={styles.subtitle}>
                Track feature drift between the model&apos;s
                reconstructed training baseline and the current
                dataset.
              </p>
            </div>

            <div
              className={`${styles.statusBadge} ${statusClass(
                summary.monitoring_status,
                styles
              )}`}
            >
              {summary.monitoring_status === "WATCH" ? (
                <AlertTriangle size={16} />
              ) : (
                <CheckCircle2 size={16} />
              )}
              {summary.monitoring_status}
            </div>
          </div>

          <div className={styles.datasetBar}>
            <div className={styles.datasetIdentity}>
              <div className={styles.datasetIcon}>
                <Database size={18} />
              </div>

              <div>
                <span className={styles.datasetLabel}>
                  DATASET
                </span>
                <strong>{data.dataset_name}</strong>
              </div>
            </div>

            <div className={styles.datasetMeta}>
              <span>
                Model <strong>{data.model.model_name}</strong>
              </span>
              <span>
                Target <strong>{data.model.target_column}</strong>
              </span>
              <span>
                Version <strong>{data.monitoring_version}</strong>
              </span>
            </div>
          </div>
        </header>

        <section className={styles.metricGrid}>
          <article className={styles.metricCard}>
            <div className={styles.metricHeader}>
              <span>Overall drift</span>
              <div className={styles.metricIcon}>
                <Gauge size={18} />
              </div>
            </div>

            <div className={styles.metricValue}>
              {formatNumber(summary.overall_drift_score)}
            </div>

            <div className={styles.metricFooter}>
              Aggregate drift signal across monitored features
            </div>
          </article>

          <article className={styles.metricCard}>
            <div className={styles.metricHeader}>
              <span>Maximum drift</span>
              <div className={styles.metricIcon}>
                <TrendingUp size={18} />
              </div>
            </div>

            <div className={styles.metricValue}>
              {formatNumber(summary.maximum_feature_drift)}
            </div>

            <div className={styles.metricFooter}>
              {strongestFeature
                ? strongestFeature.feature
                : "No feature available"}
            </div>
          </article>

          <article className={styles.metricCard}>
            <div className={styles.metricHeader}>
              <span>Features checked</span>
              <div className={styles.metricIcon}>
                <BarChart3 size={18} />
              </div>
            </div>

            <div className={styles.metricValue}>
              {summary.features_checked}
            </div>

            <div className={styles.metricFooter}>
              Features included in this monitoring run
            </div>
          </article>

          <article className={styles.metricCard}>
            <div className={styles.metricHeader}>
              <span>Moderate / High</span>
              <div className={styles.metricIcon}>
                <TriangleAlert size={18} />
              </div>
            </div>

            <div className={styles.metricValue}>
              {summary.moderate_drift_features +
                summary.high_drift_features}
            </div>

            <div className={styles.metricFooter}>
              {summary.high_drift_features} high ·{" "}
              {summary.moderate_drift_features} moderate
            </div>
          </article>
        </section>

        <section className={styles.gridTwo}>
          <article className={styles.panel}>
            <div className={styles.panelHeading}>
              <div>
                <span className={styles.sectionEyebrow}>
                  MODEL SNAPSHOT
                </span>
                <h2>Selected model</h2>
              </div>

              <ShieldCheck size={20} />
            </div>

            <div className={styles.modelName}>
              {data.model.model_name}
            </div>

            <div className={styles.detailGrid}>
              <div>
                <span>Problem type</span>
                <strong>{data.model.problem_type}</strong>
              </div>

              <div>
                <span>Target column</span>
                <strong>{data.model.target_column}</strong>
              </div>

              <div>
                <span>Training rows</span>
                <strong>
                  {data.model.training_rows.toLocaleString()}
                </strong>
              </div>

              <div>
                <span>Testing rows</span>
                <strong>
                  {data.model.testing_rows.toLocaleString()}
                </strong>
              </div>

              <div>
                <span>Model ID</span>
                <strong className={styles.mono}>
                  {data.model.model_id}
                </strong>
              </div>

              <div>
                <span>Trained</span>
                <strong>
                  {formatDate(data.model.trained_at)}
                </strong>
              </div>
            </div>
          </article>

          <article className={styles.panel}>
            <div className={styles.panelHeading}>
              <div>
                <span className={styles.sectionEyebrow}>
                  DATA COMPARISON
                </span>
                <h2>Baseline vs current</h2>
              </div>

              <Activity size={20} />
            </div>

            <div className={styles.comparison}>
              <div className={styles.comparisonBlock}>
                <span>Reconstructed baseline</span>
                <strong>
                  {data.baseline.rows.toLocaleString()}
                </strong>
                <small>
                  {data.baseline.method} · seed{" "}
                  {data.baseline.random_state}
                </small>
              </div>

              <div className={styles.comparisonArrow}>
                →
              </div>

              <div className={styles.comparisonBlock}>
                <span>Current dataset</span>
                <strong>
                  {data.current.rows.toLocaleString()}
                </strong>
                <small>Actual current dataset values</small>
              </div>
            </div>

            <div className={styles.referenceNote}>
              This development monitor reconstructs the training
              baseline using the saved training-row count and
              deterministic split configuration.
            </div>
          </article>
        </section>

        <section className={styles.panel}>
          <div className={styles.panelHeading}>
            <div>
              <span className={styles.sectionEyebrow}>
                DRIFT LANDSCAPE
              </span>
              <h2>Feature drift overview</h2>
            </div>

            <div className={styles.legend}>
              <span>
                <i className={styles.lowDot} />
                Low
              </span>
              <span>
                <i className={styles.moderateDot} />
                Moderate
              </span>
              <span>
                <i className={styles.highDot} />
                High
              </span>
            </div>
          </div>

          <div className={styles.driftBars}>
            {sortedFeatures.map((feature) => {
              const width = Math.min(
                Math.max(feature.drift_score * 100, 2),
                100
              );

              return (
                <div
                  className={styles.driftRow}
                  key={feature.feature}
                >
                  <div className={styles.driftLabel}>
                    <span>{feature.feature}</span>
                    <strong>
                      {formatNumber(feature.drift_score, 4)}
                    </strong>
                  </div>

                  <div className={styles.barTrack}>
                    <div
                      className={`${styles.barFill} ${
                        styles[
                          `${feature.severity}Fill`
                        ]
                      }`}
                      style={{ width: `${width}%` }}
                    />
                  </div>

                  <span
                    className={`${styles.severityBadge} ${severityClass(
                      feature.severity,
                      styles
                    )}`}
                  >
                    {severityLabel(feature.severity)}
                  </span>
                </div>
              );
            })}
          </div>
        </section>

        <section className={styles.panel}>
          <div className={styles.panelHeading}>
            <div>
              <span className={styles.sectionEyebrow}>
                FEATURE INSPECTION
              </span>
              <h2>Drift details</h2>
            </div>

            <span className={styles.featureCount}>
              {sortedFeatures.length} monitored
            </span>
          </div>

          <div className={styles.tableWrap}>
            <table className={styles.table}>
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Type</th>
                  <th>Drift score</th>
                  <th>Severity</th>
                  <th>Baseline unique</th>
                  <th>Current unique</th>
                  <th>Missing %</th>
                </tr>
              </thead>

              <tbody>
                {sortedFeatures.map((feature) => (
                  <tr key={feature.feature}>
                    <td>
                      <div className={styles.featureName}>
                        <span
                          className={`${styles.featureIndicator} ${
                            styles[
                              `${feature.severity}Indicator`
                            ]
                          }`}
                        />
                        {feature.feature}
                      </div>
                    </td>

                    <td>
                      <span className={styles.typeBadge}>
                        {feature.type}
                      </span>
                    </td>

                    <td>
                      <strong className={styles.score}>
                        {formatNumber(
                          feature.drift_score,
                          4
                        )}
                      </strong>
                    </td>

                    <td>
                      <span
                        className={`${styles.severityBadge} ${severityClass(
                          feature.severity,
                          styles
                        )}`}
                      >
                        {severityLabel(feature.severity)}
                      </span>
                    </td>

                    <td>
                      {feature.baseline_unique ??
                        "—"}
                    </td>

                    <td>
                      {feature.current_unique ??
                        "—"}
                    </td>

                    <td>
                      {feature.current_missing_percent !==
                      undefined
                        ? `${feature.current_missing_percent.toFixed(
                            2
                          )}%`
                        : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className={styles.gridTwo}>
          <article className={styles.panel}>
            <div className={styles.panelHeading}>
              <div>
                <span className={styles.sectionEyebrow}>
                  METHODOLOGY
                </span>
                <h2>Monitoring thresholds</h2>
              </div>
            </div>

            <div className={styles.thresholdList}>
              <div className={styles.thresholdItem}>
                <span className={styles.lowDot} />
                <div>
                  <strong>Low drift</strong>
                  <span>{data.thresholds.low}</span>
                </div>
              </div>

              <div className={styles.thresholdItem}>
                <span className={styles.moderateDot} />
                <div>
                  <strong>Moderate drift</strong>
                  <span>{data.thresholds.moderate}</span>
                </div>
              </div>

              <div className={styles.thresholdItem}>
                <span className={styles.highDot} />
                <div>
                  <strong>High drift</strong>
                  <span>{data.thresholds.high}</span>
                </div>
              </div>
            </div>

            <div className={styles.methodGrid}>
              <div>
                <span>Numeric</span>
                <strong>{data.thresholds.numeric_method}</strong>
              </div>

              <div>
                <span>Categorical</span>
                <strong>
                  {data.thresholds.categorical_method}
                </strong>
              </div>
            </div>
          </article>

          <article className={styles.panel}>
            <div className={styles.panelHeading}>
              <div>
                <span className={styles.sectionEyebrow}>
                  SYSTEM NOTES
                </span>
                <h2>Monitoring context</h2>
              </div>
            </div>

            <div className={styles.notes}>
              {data.notes.map((note, index) => (
                <div className={styles.note} key={`${note}-${index}`}>
                  <CheckCircle2 size={16} />
                  <span>{note}</span>
                </div>
              ))}
            </div>
          </article>
        </section>

        <section className={styles.historyPanel}>
          <div className={styles.historyHeader}>
            <div className={styles.panelHeading}>
              <div>
                <span className={styles.sectionEyebrow}>
                  MONITORING RECORDS
                </span>
                <h2>Monitoring history</h2>
                <p className={styles.historySubtitle}>
                  Save this evaluation and compare drift against earlier runs
                  of the same model.
                </p>
              </div>
              <History size={21} />
            </div>

            <button
              className={styles.saveRunButton}
              onClick={saveMonitoringRun}
              disabled={savingRun}
            >
              {savingRun ? (
                <RefreshCw size={16} className={styles.spin} />
              ) : (
                <Save size={16} />
              )}
              {savingRun ? "Saving run..." : "Run & save monitoring"}
            </button>
          </div>

          {historyError && (
            <div className={styles.historyError} role="alert">
              {historyError}
            </div>
          )}

          {historyLoading ? (
            <div className={styles.historyEmpty}>
              <RefreshCw size={17} className={styles.spin} />
              Loading monitoring history...
            </div>
          ) : history?.runs.length ? (
            <div className={styles.historyList}>
              {history.runs.map((run) => {
                const TrendIcon =
                  run.trend === "improving"
                    ? TrendingDown
                    : run.trend === "worsening"
                    ? TrendingUp
                    : run.trend === "stable"
                    ? Minus
                    : Clock3;

                return (
                  <button
                    type="button"
                    className={`${styles.historyRow} ${
                      selectedRun?.id === run.id ? styles.historyRowActive : ""
                    }`}
                    key={run.id}
                    onClick={() => openHistoricalRun(run.id)}
                  >
                    <span className={styles.historyRunIcon}>
                      <Clock3 size={17} />
                    </span>

                    <span className={styles.historyRunMain}>
                      <strong>Run #{run.id}</strong>
                      <small>{formatDate(run.created_at || "")}</small>
                    </span>

                    <span className={styles.historyMetric}>
                      <small>Overall drift</small>
                      <strong>
                        {run.overall_drift_score === null
                          ? "—"
                          : formatNumber(run.overall_drift_score, 4)}
                      </strong>
                    </span>

                    <span className={styles.historyMetric}>
                      <small>Max feature drift</small>
                      <strong>
                        {run.max_feature_drift === null
                          ? "—"
                          : formatNumber(run.max_feature_drift, 4)}
                      </strong>
                    </span>

                    <span className={`${styles.trendBadge} ${styles[`trend${run.trend}`]}`}>
                      <TrendIcon size={14} />
                      {run.trend === "first_run"
                        ? "First run"
                        : run.trend}
                    </span>

                    <ChevronRight size={17} className={styles.historyChevron} />
                  </button>
                );
              })}
            </div>
          ) : (
            <div className={styles.historyEmpty}>
              <History size={19} />
              <div>
                <strong>No saved monitoring runs yet</strong>
                <span>
                  Select “Run & save monitoring” to create your first historical
                  snapshot.
                </span>
              </div>
            </div>
          )}

          {detailLoading && (
            <div className={styles.historyDetailLoading}>
              <RefreshCw size={16} className={styles.spin} />
              Loading selected run...
            </div>
          )}

          {selectedRun && (
            <div className={styles.historyDetail}>
              <div className={styles.historyDetailHeader}>
                <div>
                  <span className={styles.sectionEyebrow}>
                    HISTORICAL INSPECTION
                  </span>
                  <h3>Run #{selectedRun.id}</h3>
                  <p>{formatDate(selectedRun.created_at || "")}</p>
                </div>
                <button
                  type="button"
                  className={styles.closeDetailButton}
                  onClick={() => setSelectedRun(null)}
                >
                  Close
                </button>
              </div>

              <div className={styles.historyDetailMetrics}>
                <div>
                  <span>Overall drift</span>
                  <strong>
                    {selectedRun.overall_drift_score === null
                      ? "—"
                      : formatNumber(selectedRun.overall_drift_score, 4)}
                  </strong>
                </div>
                <div>
                  <span>Maximum feature drift</span>
                  <strong>
                    {selectedRun.max_feature_drift === null
                      ? "—"
                      : formatNumber(selectedRun.max_feature_drift, 4)}
                  </strong>
                </div>
                <div>
                  <span>Previous run score</span>
                  <strong>
                    {selectedRun.comparison.previous_drift_score === null
                      ? "—"
                      : formatNumber(
                          selectedRun.comparison.previous_drift_score,
                          4
                        )}
                  </strong>
                </div>
                <div>
                  <span>Drift change</span>
                  <strong>
                    {selectedRun.comparison.drift_change === null
                      ? "—"
                      : `${selectedRun.comparison.drift_change > 0 ? "+" : ""}${formatNumber(
                          selectedRun.comparison.drift_change,
                          4
                        )}`}
                  </strong>
                </div>
              </div>

              <div className={styles.historyDetailFooter}>
                <span>
                  Trend: <strong>{selectedRun.comparison.trend.replace("_", " ")}</strong>
                </span>
                <span>
                  {selectedRun.results.features?.length || 0} feature results stored
                </span>
              </div>

              {selectedRun.results.features?.length ? (
                <div className={styles.tableWrap}>
                  <table className={styles.table}>
                    <thead>
                      <tr>
                        <th>Historical feature</th>
                        <th>Type</th>
                        <th>Drift score</th>
                        <th>Severity</th>
                      </tr>
                    </thead>
                    <tbody>
                      {[...selectedRun.results.features]
                        .sort((a, b) => b.drift_score - a.drift_score)
                        .map((feature) => (
                          <tr key={feature.feature}>
                            <td>{feature.feature}</td>
                            <td>{feature.type}</td>
                            <td>
                              <strong className={styles.score}>
                                {formatNumber(feature.drift_score, 4)}
                              </strong>
                            </td>
                            <td>
                              <span
                                className={`${styles.severityBadge} ${severityClass(
                                  feature.severity,
                                  styles
                                )}`}
                              >
                                {severityLabel(feature.severity)}
                              </span>
                            </td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className={styles.historyDetailEmpty}>
                  No feature-level results were stored for this run.
                </p>
              )}
            </div>
          )}
        </section>

        <footer className={styles.footer}>
          <div className={styles.footerBrand}>
            <ShieldCheck size={17} />
            AegisAI Model Intelligence
          </div>

          <span>
            Drift is an analytical signal, not proof of model
            failure.
          </span>
        </footer>
      </div>
    </main>
  );
}