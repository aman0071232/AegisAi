 "use client";

import {
  ArrowLeft,
  BrainCircuit,
  CheckCircle2,
  Clock3,
  Database,
  GitBranch,
  Gauge,
  Layers3,
  RefreshCw,
  Search,
  Sparkles,
  Target,
  Trophy,
} from "lucide-react";
import { useRouter, useSearchParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useState } from "react";
import { getAuthHeaders } from "@/lib/auth";
import styles from "./models.module.css";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000";

type MetricMap = Record<string, number | string | null>;

type FeatureImportance = {
  name: string;
  importance: number;
};

type ModelRecord = {
  id: number;
  model_id: string;
  model_name: string;
  problem_type: string;
  target_column: string;
  metrics: MetricMap;
  feature_importance: FeatureImportance[];
  feature_audit: {
    target_column?: string;
    excluded_features?: Array<{
      name: string;
      reason?: string;
      type?: string;
    }>;
    usable_features?: Array<string | Record<string, unknown>>;
    potential_leakage_columns?: string[];
  };
  model_path?: string;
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

function formatMetricValue(value: unknown) {
  if (typeof value !== "number") return String(value ?? "—");
  if (Math.abs(value) >= 1000) return value.toLocaleString();
  return value.toFixed(4);
}

function formatDate(value: string) {
  if (!value) return "Unknown";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString(undefined, {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function getPrimaryMetric(model: ModelRecord) {
  if (model.problem_type === "regression") {
    return {
      label: "R²",
      value: model.metrics?.r2_score,
    };
  }

  return {
    label: "Accuracy",
    value: model.metrics?.accuracy,
  };
}

export default function ModelRegistryPage() {
  const router = useRouter();
  const searchParams = useSearchParams();

  const datasetId = searchParams.get("id") || "";

  const [history, setHistory] = useState<HistoryResponse | null>(null);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [query, setQuery] = useState("");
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

      if (silent) setRefreshing(true);
      else setLoading(true);

      setError("");

      try {
        const response = await fetch(
          `${API_BASE}/datasets/${datasetId}/ml/history`,
          { headers: getAuthHeaders(), cache: "no-store" }
        );

        const data = await response.json();

        if (!response.ok) {
          throw new Error(
            data?.detail || "Unable to load model history."
          );
        }

        setHistory(data);

        if (data.models?.length) {
          setSelectedId((current) => current ?? data.models[0].id);
        }
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Unable to load model history."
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

  const filteredModels = useMemo(() => {
    const models = history?.models || [];
    const normalized = query.trim().toLowerCase();

    if (!normalized) return models;

    return models.filter((model) =>
      [
        model.model_name,
        model.model_id,
        model.problem_type,
        model.target_column,
      ]
        .join(" ")
        .toLowerCase()
        .includes(normalized)
    );
  }, [history, query]);

  const selectedModel = useMemo(() => {
    const models = history?.models || [];
    return (
      models.find((model) => model.id === selectedId) ||
      filteredModels[0] ||
      models[0] ||
      null
    );
  }, [history, selectedId, filteredModels]);

  const summary = useMemo(() => {
    const models = history?.models || [];

    if (!models.length) {
      return {
        total: 0,
        regression: 0,
        classification: 0,
        latest: "—",
      };
    }

    return {
      total: models.length,
      regression: models.filter(
        (model) => model.problem_type === "regression"
      ).length,
      classification: models.filter(
        (model) => model.problem_type === "classification"
      ).length,
      latest: formatDate(models[0].created_at),
    };
  }, [history]);

  const topFeatures = useMemo(() => {
    if (!selectedModel?.feature_importance) return [];

    return [...selectedModel.feature_importance]
      .sort((a, b) => b.importance - a.importance)
      .slice(0, 8);
  }, [selectedModel]);

  const maxImportance =
    Math.max(
      ...topFeatures.map((feature) => feature.importance),
      1
    );

  if (loading) {
    return (
      <main className={styles.loadingPage}>
        <div className={styles.loadingOrb}>
          <BrainCircuit size={30} />
        </div>
        <h2>Loading Model Registry</h2>
        <p>Reading training metadata from PostgreSQL.</p>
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
              router.push(`/workspace?id=${datasetId}`)
            }
          >
            <ArrowLeft size={17} />
            Workspace
          </button>

          <div className={styles.brand}>
            <span className={styles.brandIcon}>
              <BrainCircuit size={18} />
            </span>
            <span>AegisAI</span>
            <span className={styles.slash}>/</span>
            <span className={styles.muted}>Model Registry</span>
          </div>

          <div className={styles.liveStatus}>
            <span />
            PostgreSQL Connected
          </div>
        </header>

        <section className={styles.hero}>
          <div>
            <div className={styles.eyebrow}>
              <Sparkles size={14} />
              TRAINING HISTORY
            </div>

            <h1>
              Every experiment.
              <br />
              <span>One source of truth.</span>
            </h1>

            <p>
              Track trained models, compare their evaluation metrics,
              inspect feature signals, and keep a searchable record of
              every ML experiment.
            </p>
          </div>

          <div className={styles.datasetCard}>
            <Database size={18} />
            <div>
              <strong>
                {history?.dataset_name || "Dataset"}
              </strong>
              <span>Dataset #{datasetId}</span>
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

        <section className={styles.statsGrid}>
          <article className={styles.statCard}>
            <div className={styles.statIcon}>
              <Layers3 size={18} />
            </div>
            <span>Models trained</span>
            <strong>{summary.total}</strong>
          </article>

          <article className={styles.statCard}>
            <div className={styles.statIcon}>
              <Gauge size={18} />
            </div>
            <span>Regression runs</span>
            <strong>{summary.regression}</strong>
          </article>

          <article className={styles.statCard}>
            <div className={styles.statIcon}>
              <Target size={18} />
            </div>
            <span>Classification runs</span>
            <strong>{summary.classification}</strong>
          </article>

          <article className={styles.statCard}>
            <div className={styles.statIcon}>
              <Clock3 size={18} />
            </div>
            <span>Latest training</span>
            <strong className={styles.dateValue}>
              {summary.latest}
            </strong>
          </article>
        </section>

        <section className={styles.workspaceGrid}>
          <div className={styles.listPanel}>
            <div className={styles.panelHeader}>
              <div>
                <span className={styles.panelEyebrow}>
                  MODEL RUNS
                </span>
                <h2>Training history</h2>
              </div>

              <button
                className={styles.refreshButton}
                onClick={() => loadHistory(true)}
                disabled={refreshing}
                title="Refresh"
              >
                <RefreshCw
                  size={16}
                  className={refreshing ? styles.spin : ""}
                />
              </button>
            </div>

            <div className={styles.searchBox}>
              <Search size={16} />
              <input
                value={query}
                onChange={(event) =>
                  setQuery(event.target.value)
                }
                placeholder="Search model, target or problem type..."
              />
            </div>

            {filteredModels.length === 0 ? (
              <div className={styles.empty}>
                <Layers3 size={30} />
                <h3>No model runs found</h3>
                <p>
                  Train a model from Model Lab and it will appear here.
                </p>
              </div>
            ) : (
              <div className={styles.modelList}>
                {filteredModels.map((model) => {
                  const primary = getPrimaryMetric(model);
                  const active = model.id === selectedModel?.id;

                  return (
                    <button
                      key={model.id}
                      className={`${styles.modelRow} ${
                        active ? styles.modelRowActive : ""
                      }`}
                      onClick={() => setSelectedId(model.id)}
                    >
                      <div className={styles.modelLogo}>
                        <BrainCircuit size={17} />
                      </div>

                      <div className={styles.modelMain}>
                        <div className={styles.modelTitle}>
                          <strong>{model.model_name}</strong>
                          {active && (
                            <span className={styles.activePill}>
                              Selected
                            </span>
                          )}
                        </div>

                        <span className={styles.modelMeta}>
                          {model.problem_type} · target{" "}
                          <b>{model.target_column}</b>
                        </span>

                        <span className={styles.modelTime}>
                          {formatDate(model.created_at)}
                        </span>
                      </div>

                      <div className={styles.metricMini}>
                        <span>{primary.label}</span>
                        <strong>
                          {formatMetricValue(primary.value)}
                        </strong>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          <div className={styles.detailPanel}>
            {!selectedModel ? (
              <div className={styles.emptyDetail}>
                <Trophy size={34} />
                <h2>Select a model</h2>
                <p>
                  Choose a training run to inspect its metadata and
                  feature signals.
                </p>
              </div>
            ) : (
              <>
                <div className={styles.detailHeader}>
                  <div>
                    <span className={styles.panelEyebrow}>
                      MODEL DETAIL
                    </span>
                    <h2>{selectedModel.model_name}</h2>
                    <p>
                      {selectedModel.model_id}
                    </p>
                  </div>

                  <div className={styles.completed}>
                    <CheckCircle2 size={16} />
                    Completed
                  </div>
                </div>

                <div className={styles.detailMeta}>
                  <div>
                    <span>Problem</span>
                    <strong>
                      {selectedModel.problem_type}
                    </strong>
                  </div>
                  <div>
                    <span>Target</span>
                    <strong>
                      {selectedModel.target_column}
                    </strong>
                  </div>
                  <div>
                    <span>Train rows</span>
                    <strong>
                      {selectedModel.training_rows.toLocaleString()}
                    </strong>
                  </div>
                  <div>
                    <span>Test rows</span>
                    <strong>
                      {selectedModel.testing_rows.toLocaleString()}
                    </strong>
                  </div>
                </div>

                <div className={styles.section}>
                  <div className={styles.sectionTitle}>
                    <GitBranch size={16} />
                    Evaluation metrics
                  </div>

                  <div className={styles.metricGrid}>
                    {Object.entries(
                      selectedModel.metrics || {}
                    ).map(([key, value]) => (
                      <div className={styles.metricCard} key={key}>
                        <span>
                          {key.replaceAll("_", " ")}
                        </span>
                        <strong>
                          {formatMetricValue(value)}
                        </strong>
                      </div>
                    ))}
                  </div>
                </div>

                <div className={styles.section}>
                  <div className={styles.sectionTitle}>
                    <Gauge size={16} />
                    Top feature importance
                  </div>

                  {topFeatures.length === 0 ? (
                    <div className={styles.noData}>
                      No feature-importance values were stored for
                      this run.
                    </div>
                  ) : (
                    <div className={styles.featureList}>
                      {topFeatures.map((feature) => (
                        <div
                          className={styles.featureItem}
                          key={feature.name}
                        >
                          <div className={styles.featureLine}>
                            <span>{feature.name}</span>
                            <strong>
                              {feature.importance.toFixed(4)}
                            </strong>
                          </div>
                          <div className={styles.barTrack}>
                            <div
                              className={styles.barFill}
                              style={{
                                width: `${Math.max(
                                  4,
                                  (feature.importance /
                                    maxImportance) *
                                    100
                                )}%`,
                              }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className={styles.auditBox}>
                  <div>
                    <span>FEATURE AUDIT</span>
                    <strong>
                      {selectedModel.feature_audit
                        ?.excluded_features?.length || 0}{" "}
                      excluded
                    </strong>
                  </div>
                  <p>
                    AegisAI stores the feature-audit metadata with the
                    training run so you can inspect why columns were
                    excluded from the model.
                  </p>
                </div>
              </>
            )}
          </div>
        </section>
      </div>
    </main>
  );
}
