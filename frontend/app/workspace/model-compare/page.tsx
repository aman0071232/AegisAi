"use client";

import {
  ArrowLeft,
  BarChart3,
  CheckCircle2,
  Database,
  GitCompareArrows,
  RefreshCw,
  ShieldCheck,
  Target,
} from "lucide-react";
import { useRouter, useSearchParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useState } from "react";
import { getAuthHeaders } from "@/lib/auth";
import styles from "./compare.module.css";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000";

type MetricMap = Record<string, number | string | null>;

type ModelRecord = {
  id: number;
  model_id: string;
  model_name: string;
  problem_type: string;
  target_column: string;
  metrics: MetricMap;
  feature_importance: Array<{
    feature?: string;
    name?: string;
    importance: number;
  }>;
  feature_audit: {
    usable_features?: Array<string | Record<string, unknown>>;
    excluded_features?: Array<{
      name?: string;
      reason?: string;
    }>;
  };
  training_rows: number;
  testing_rows: number;
  created_at: string;
};

type HistoryResponse = {
  dataset_id: number;
  dataset_name: string;
  count: number;
  models: ModelRecord[];
};

function metricLabel(key: string) {
  const labels: Record<string, string> = {
    r2_score: "R²",
    mae: "MAE",
    rmse: "RMSE",
    accuracy: "Accuracy",
    f1_score: "F1 Score",
    roc_auc: "ROC-AUC",
    precision: "Precision",
    recall: "Recall",
  };

  return labels[key] || key.replace(/_/g, " ");
}

function formatValue(value: unknown) {
  if (typeof value === "number") {
    return value.toLocaleString(undefined, {
      maximumFractionDigits: 4,
    });
  }

  return String(value ?? "—");
}

function formatDate(value: string) {
  if (!value) return "—";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return value;
  }

  return date.toLocaleDateString(undefined, {
    day: "2-digit",
    month: "short",
    year: "numeric",
  });
}

function metricEntries(model: ModelRecord) {
  return Object.entries(model.metrics || {}).filter(
    ([, value]) => value !== null && value !== undefined
  );
}

function collectMetricKeys(models: ModelRecord[]) {
  const keys = new Set<string>();

  models.forEach((model) => {
    metricEntries(model).forEach(([key]) => keys.add(key));
  });

  return Array.from(keys);
}

export default function ModelComparePage() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const datasetId = searchParams.get("id") || "";

  const [history, setHistory] = useState<HistoryResponse | null>(null);
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");

  const loadHistory = useCallback(
    async (silent = false) => {
      if (!datasetId) {
        setError("A dataset id is required.");
        setLoading(false);
        return;
      }

      silent ? setRefreshing(true) : setLoading(true);
      setError("");

      try {
        const response = await fetch(
          `${API_BASE}/datasets/${datasetId}/ml/history`,
          { cache: "no-store", headers: getAuthHeaders() }
        );

        const data = await response.json();

        if (!response.ok) {
          throw new Error(
            data?.detail || "Unable to load model history."
          );
        }

        setHistory(data);

        setSelectedIds((current) => {
          const valid = current.filter((id) =>
            data.models.some(
              (model: ModelRecord) => model.id === id
            )
          );

          if (valid.length > 0) {
            return valid;
          }

          return data.models
            .slice(0, Math.min(3, data.models.length))
            .map((model: ModelRecord) => model.id);
        });
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Unable to load model comparison data."
        );
      } finally {
        setLoading(false);
        setRefreshing(false);
      }
    },
    [datasetId]
  );

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const selectedModels = useMemo(
    () =>
      history?.models.filter((model) =>
        selectedIds.includes(model.id)
      ) || [],
    [history, selectedIds]
  );

  const metricKeys = useMemo(
    () => collectMetricKeys(selectedModels),
    [selectedModels]
  );

  function toggleModel(id: number) {
    setSelectedIds((current) => {
      if (current.includes(id)) {
        return current.filter((item) => item !== id);
      }

      if (current.length >= 4) {
        return current;
      }

      return [...current, id];
    });
  }

  if (loading) {
    return (
      <main className={styles.loadingPage}>
        <div className={styles.loadingOrb}>
          <GitCompareArrows size={30} />
        </div>
        <h2>Loading Model Comparison</h2>
        <p>Reading saved experiments from PostgreSQL.</p>
      </main>
    );
  }

  return (
    <main className={styles.page}>
      <div className={styles.glowOne} />
      <div className={styles.glowTwo} />

      <div className={styles.shell}>
        <header className={styles.topbar}>
          <button
            className={styles.backButton}
            onClick={() =>
              router.push(
                `/workspace/model-registry?id=${datasetId}`
              )
            }
          >
            <ArrowLeft size={17} />
            Model Registry
          </button>

          <div className={styles.productMark}>
            <span className={styles.markIcon}>
              <GitCompareArrows size={19} />
            </span>
            <span>AegisAI</span>
            <span className={styles.markDivider}>/</span>
            <span className={styles.markSection}>
              Model Compare
            </span>
          </div>

          <div className={styles.topStatus}>
            <span className={styles.statusDot} />
            COMPARISON VIEW
          </div>
        </header>

        <section className={styles.hero}>
          <div className={styles.heroCopy}>
            <div className={styles.eyebrow}>
              <GitCompareArrows size={14} />
              MODEL COMPARISON
            </div>

            <h1>
              Compare the
              <br />
              <span>experiments.</span>
            </h1>

            <p>
              Put saved training runs side by side. Compare their
              recorded metrics, feature counts, training size, and
              experiment metadata without changing the underlying
              models.
            </p>
          </div>

          <div className={styles.heroMeta}>
            <div className={styles.datasetCard}>
              <Database size={19} />
              <div>
                <strong>
                  {history?.dataset_name || "Dataset"}
                </strong>
                <span>
                  Dataset #{datasetId} · {history?.count ?? 0} runs
                </span>
              </div>
            </div>
          </div>
        </section>

        {error && (
          <div className={styles.errorBanner}>
            <span>{error}</span>
            <button onClick={() => loadHistory()}>
              Retry
            </button>
          </div>
        )}

        {history?.models?.length ? (
          <>
            <section className={styles.selectorSection}>
              <div>
                <span className={styles.panelEyebrow}>
                  01 / SELECT EXPERIMENTS
                </span>
                <h2>Choose up to four runs.</h2>
                <p>
                  Selection only changes the comparison view. It
                  does not retrain or modify any model.
                </p>
              </div>

              <button
                className={styles.refreshButton}
                onClick={() => loadHistory(true)}
                disabled={refreshing}
              >
                <RefreshCw
                  size={16}
                  className={refreshing ? styles.spin : ""}
                />
                Refresh
              </button>
            </section>

            <div className={styles.modelSelector}>
              {history.models.map((model) => {
                const selected = selectedIds.includes(model.id);

                return (
                  <button
                    key={model.id}
                    className={`${styles.modelChip} ${
                      selected ? styles.modelChipActive : ""
                    }`}
                    onClick={() => toggleModel(model.id)}
                  >
                    <span className={styles.chipIcon}>
                      {selected ? (
                        <CheckCircle2 size={16} />
                      ) : (
                        <BarChart3 size={16} />
                      )}
                    </span>

                    <span>
                      <strong>{model.model_name}</strong>
                      <small>
                        {model.problem_type} · {model.target_column}
                      </small>
                    </span>
                  </button>
                );
              })}
            </div>

            {selectedModels.length > 0 ? (
              <>
                <section className={styles.compareSection}>
                  <div className={styles.sectionHeading}>
                    <span className={styles.panelEyebrow}>
                      02 / EVALUATION
                    </span>
                    <h2>Recorded metrics.</h2>
                  </div>

                  <div className={styles.compareTable}>
                    <div className={styles.tableHead}>
                      <div>METRIC</div>
                      {selectedModels.map((model) => (
                        <div key={model.id}>
                          {model.model_name}
                        </div>
                      ))}
                    </div>

                    {metricKeys.map((key) => (
                      <div className={styles.tableRow} key={key}>
                        <div className={styles.metricName}>
                          {metricLabel(key)}
                        </div>

                        {selectedModels.map((model) => (
                          <div key={model.id}>
                            {formatValue(model.metrics[key])}
                          </div>
                        ))}
                      </div>
                    ))}
                  </div>

                  {metricKeys.length === 0 && (
                    <div className={styles.emptyBox}>
                      No evaluation metrics are stored for the
                      selected runs.
                    </div>
                  )}
                </section>

                <section className={styles.compareSection}>
                  <div className={styles.sectionHeading}>
                    <span className={styles.panelEyebrow}>
                      03 / TRAINING FOOTPRINT
                    </span>
                    <h2>How each experiment was trained.</h2>
                  </div>

                  <div className={styles.experimentGrid}>
                    {selectedModels.map((model) => (
                      <article
                        className={styles.experimentCard}
                        key={model.id}
                      >
                        <div className={styles.experimentTop}>
                          <div className={styles.experimentIcon}>
                            <Target size={17} />
                          </div>

                          <div>
                            <span className={styles.miniLabel}>
                              EXPERIMENT
                            </span>
                            <h3>{model.model_name}</h3>
                          </div>
                        </div>

                        <div className={styles.experimentMeta}>
                          <div>
                            <span>PROBLEM</span>
                            <strong>
                              {model.problem_type}
                            </strong>
                          </div>

                          <div>
                            <span>TARGET</span>
                            <strong>
                              {model.target_column}
                            </strong>
                          </div>

                          <div>
                            <span>TRAINING</span>
                            <strong>
                              {model.training_rows.toLocaleString()}
                            </strong>
                          </div>

                          <div>
                            <span>TESTING</span>
                            <strong>
                              {model.testing_rows.toLocaleString()}
                            </strong>
                          </div>
                        </div>

                        <div className={styles.featureFootprint}>
                          <div>
                            <span>USABLE FEATURES</span>
                            <strong>
                              {model.feature_audit?.usable_features
                                ?.length ?? 0}
                            </strong>
                          </div>

                          <div>
                            <span>EXCLUDED</span>
                            <strong>
                              {model.feature_audit?.excluded_features
                                ?.length ?? 0}
                            </strong>
                          </div>
                        </div>

                        <div className={styles.created}>
                          Trained {formatDate(model.created_at)}
                        </div>
                      </article>
                    ))}
                  </div>
                </section>

                <section className={styles.compareSection}>
                  <div className={styles.sectionHeading}>
                    <span className={styles.panelEyebrow}>
                      04 / FEATURE SIGNALS
                    </span>
                    <h2>Recorded feature importance.</h2>
                  </div>

                  <div className={styles.signalGrid}>
                    {selectedModels.map((model) => {
                      const features = [
                        ...(model.feature_importance || []),
                      ]
                        .map((item) => ({
                          name:
                            item.feature ||
                            item.name ||
                            "Feature",
                          importance:
                            Number(item.importance) || 0,
                        }))
                        .sort(
                          (a, b) =>
                            Math.abs(b.importance) -
                            Math.abs(a.importance)
                        )
                        .slice(0, 6);

                      const maxImportance =
                        Math.max(
                          ...features.map((item) =>
                            Math.abs(item.importance)
                          ),
                          1
                        );

                      return (
                        <article
                          className={styles.signalCard}
                          key={model.id}
                        >
                          <div className={styles.signalHeader}>
                            <div>
                              <span className={styles.miniLabel}>
                                {model.model_name}
                              </span>
                              <h3>Top recorded signals</h3>
                            </div>

                            <ShieldCheck
                              size={18}
                            />
                          </div>

                          {features.length ? (
                            <div className={styles.signalList}>
                              {features.map((feature) => (
                                <div
                                  className={styles.signal}
                                  key={feature.name}
                                >
                                  <div
                                    className={
                                      styles.signalLine
                                    }
                                  >
                                    <span>
                                      {feature.name}
                                    </span>
                                    <strong>
                                      {formatValue(
                                        feature.importance
                                      )}
                                    </strong>
                                  </div>

                                  <div
                                    className={
                                      styles.signalTrack
                                    }
                                  >
                                    <span
                                      style={{
                                        width: `${Math.min(
                                          100,
                                          (Math.abs(
                                            feature.importance
                                          ) /
                                            maxImportance) *
                                            100
                                        )}%`,
                                      }}
                                    />
                                  </div>
                                </div>
                              ))}
                            </div>
                          ) : (
                            <div className={styles.noSignals}>
                              No feature-importance records were
                              saved for this run.
                            </div>
                          )}
                        </article>
                      );
                    })}
                  </div>
                </section>

                <div className={styles.groundingNote}>
                  <ShieldCheck size={17} />
                  <div>
                    <strong>Grounded comparison</strong>
                    <p>
                      Every value on this page comes from the
                      saved model-training records. AegisAI does not
                      generate a synthetic score or declare a
                      universal winner between models.
                    </p>
                  </div>
                </div>
              </>
            ) : (
              <div className={styles.emptyBox}>
                Select at least one experiment to begin comparing
                saved training metadata.
              </div>
            )}
          </>
        ) : (
          <div className={styles.emptyPage}>
            <GitCompareArrows size={34} />
            <h2>No experiments available</h2>
            <p>
              Train a model in Model Lab first. Saved experiments
              will appear here automatically.
            </p>
          </div>
        )}
      </div>
    </main>
  );
}
