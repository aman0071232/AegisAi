"use client";

import {
  ArrowLeft,
  CheckCircle2,
  CircleAlert,
  Clock3,
  Database,
  FileCheck2,
  GitBranch,
  Layers3,
  RefreshCw,
  ShieldCheck,
  Target,
  TriangleAlert,
  XCircle,
} from "lucide-react";
import { useRouter, useSearchParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useState } from "react";
import styles from "./governance.module.css";
import { getAuthHeaders } from "@/lib/auth";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000";

type MetricMap = Record<string, number | string | null>;

type AuditFeature = {
  name?: string;
  reason?: string;
  type?: string;
};

type FeatureAudit = {
  target_column?: string;
  excluded_features?: AuditFeature[];
  usable_features?: Array<string | Record<string, unknown>>;
  identifier_columns?: string[];
  date_columns?: string[];
  potential_leakage_columns?: string[];
};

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
  feature_audit: FeatureAudit;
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

type CheckStatus = "pass" | "warning" | "info";

type GovernanceCheck = {
  title: string;
  detail: string;
  status: CheckStatus;
};

function formatDate(value: string) {
  if (!value) return "Unknown";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return value;
  }

  return date.toLocaleString(undefined, {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function metricEntries(metrics: MetricMap) {
  return Object.entries(metrics || {}).filter(
    ([, value]) => value !== null && value !== undefined
  );
}

function metricLabel(key: string) {
  const labels: Record<string, string> = {
    r2_score: "R²",
    mae: "MAE",
    rmse: "RMSE",
    accuracy: "Accuracy",
    f1_score: "F1 Score",
    roc_auc: "ROC-AUC",
  };

  return labels[key] || key.replace(/_/g, " ");
}

function formatMetric(value: unknown) {
  if (typeof value !== "number") {
    return String(value ?? "—");
  }

  return value.toLocaleString(undefined, {
    maximumFractionDigits: 4,
  });
}

function getChecks(model: ModelRecord): GovernanceCheck[] {
  const audit = model.feature_audit || {};
  const leakage = audit.potential_leakage_columns || [];
  const excluded = audit.excluded_features || [];
  const usable = audit.usable_features || [];
  const metrics = metricEntries(model.metrics);

  return [
    {
      title: "Target definition",
      detail: model.target_column
        ? `Target column: ${model.target_column}`
        : "No target column is recorded.",
      status: model.target_column ? "pass" : "warning",
    },
    {
      title: "Train / test split",
      detail:
        model.training_rows > 0 && model.testing_rows > 0
          ? `${model.training_rows.toLocaleString()} training rows · ${model.testing_rows.toLocaleString()} testing rows`
          : "Training or testing row count is missing.",
      status:
        model.training_rows > 0 && model.testing_rows > 0
          ? "pass"
          : "warning",
    },
    {
      title: "Feature audit",
      detail:
        usable.length > 0
          ? `${usable.length} usable feature${
              usable.length === 1 ? "" : "s"
            } recorded; ${excluded.length} excluded.`
          : "No usable-feature list is recorded.",
      status: usable.length > 0 ? "pass" : "warning",
    },
    {
      title: "Leakage signals",
      detail:
        leakage.length === 0
          ? "No potential target-leakage columns are recorded by the training audit."
          : `${leakage.length} potential leakage column${
              leakage.length === 1 ? "" : "s"
            } recorded: ${leakage.join(", ")}.`,
      status: leakage.length === 0 ? "pass" : "warning",
    },
    {
      title: "Evaluation metrics",
      detail:
        metrics.length > 0
          ? `${metrics.length} evaluation metric${
              metrics.length === 1 ? "" : "s"
            } stored with the run.`
          : "No evaluation metrics are stored.",
      status: metrics.length > 0 ? "pass" : "warning",
    },
    {
      title: "Artifact metadata",
      detail: model.model_path
        ? "A saved model artifact path is recorded in the registry."
        : "No saved model artifact path is recorded.",
      status: model.model_path ? "info" : "warning",
    },
  ];
}

function statusIcon(status: CheckStatus) {
  if (status === "pass") {
    return <CheckCircle2 size={17} />;
  }

  if (status === "warning") {
    return <TriangleAlert size={17} />;
  }

  return <FileCheck2 size={17} />;
}

export default function ModelGovernancePage() {
  const router = useRouter();
  const searchParams = useSearchParams();

  const datasetId = searchParams.get("id") || "";

  const [history, setHistory] = useState<HistoryResponse | null>(null);
  const [selectedId, setSelectedId] = useState<number | null>(null);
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

      if (silent) {
        setRefreshing(true);
      } else {
        setLoading(true);
      }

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

        if (
          selectedId === null &&
          data.models?.length > 0
        ) {
          setSelectedId(data.models[0].id);
        } else if (
          selectedId !== null &&
          !data.models?.some(
            (model: ModelRecord) => model.id === selectedId
          )
        ) {
          setSelectedId(data.models?.[0]?.id ?? null);
        }
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Unable to load model governance data."
        );
      } finally {
        setLoading(false);
        setRefreshing(false);
      }
    },
    [datasetId, selectedId]
  );

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const selectedModel = useMemo(
    () =>
      history?.models.find(
        (model) => model.id === selectedId
      ) || history?.models?.[0] || null,
    [history, selectedId]
  );

  const checks = useMemo(
    () => (selectedModel ? getChecks(selectedModel) : []),
    [selectedModel]
  );

  const passCount = checks.filter(
    (check) => check.status === "pass"
  ).length;

  const warningCount = checks.filter(
    (check) => check.status === "warning"
  ).length;

  if (loading) {
    return (
      <main className={styles.loadingPage}>
        <div className={styles.loadingOrb}>
          <ShieldCheck size={30} />
        </div>
        <h2>Loading Model Governance</h2>
        <p>Reading model audit metadata from PostgreSQL.</p>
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
              router.push(`/workspace/model-registry?id=${datasetId}`)
            }
          >
            <ArrowLeft size={17} />
            Model Registry
          </button>

          <div className={styles.productMark}>
            <span className={styles.markIcon}>
              <ShieldCheck size={19} />
            </span>
            <span>AegisAI</span>
            <span className={styles.markDivider}>/</span>
            <span className={styles.markSection}>
              Model Governance
            </span>
          </div>

          <div className={styles.topStatus}>
            <span className={styles.statusDot} />
            GOVERNANCE VIEW
          </div>
        </header>

        <section className={styles.hero}>
          <div className={styles.heroCopy}>
            <div className={styles.eyebrow}>
              <ShieldCheck size={14} />
              MODEL GOVERNANCE
            </div>

            <h1>
              Know what was
              <br />
              <span>trained. And why.</span>
            </h1>

            <p>
              Inspect the recorded training setup, feature audit,
              evaluation metadata, leakage signals, and model
              artifact information before using a saved experiment.
            </p>
          </div>

          <div className={styles.heroMeta}>
            <div className={styles.datasetCard}>
              <Database size={19} />
              <div>
                <strong>
                  {history?.dataset_name || "Dataset"}
                </strong>
                <span>Dataset #{datasetId}</span>
              </div>
            </div>
          </div>
        </section>

        {error && (
          <div className={styles.errorBanner}>
            <CircleAlert size={16} />
            <span>{error}</span>
            <button onClick={() => loadHistory()}>
              Retry
            </button>
          </div>
        )}

        {history?.models?.length ? (
          <>
            <section className={styles.summaryGrid}>
              <article className={styles.summaryCard}>
                <div className={styles.summaryIcon}>
                  <Layers3 size={18} />
                </div>
                <span>Models registered</span>
                <strong>{history.count}</strong>
              </article>

              <article className={styles.summaryCard}>
                <div className={styles.summaryIcon}>
                  <CheckCircle2 size={18} />
                </div>
                <span>Checks passed</span>
                <strong>{passCount}</strong>
              </article>

              <article className={styles.summaryCard}>
                <div className={styles.summaryIcon}>
                  <TriangleAlert size={18} />
                </div>
                <span>Review signals</span>
                <strong>{warningCount}</strong>
              </article>

              <article className={styles.summaryCard}>
                <div className={styles.summaryIcon}>
                  <Clock3 size={18} />
                </div>
                <span>Selected training</span>
                <strong className={styles.dateValue}>
                  {selectedModel
                    ? formatDate(selectedModel.created_at)
                    : "—"}
                </strong>
              </article>
            </section>

            <section className={styles.workspaceGrid}>
              <div className={styles.modelPanel}>
                <div className={styles.panelHeader}>
                  <div>
                    <span className={styles.panelEyebrow}>
                      REGISTERED MODELS
                    </span>
                    <h2>Select an experiment</h2>
                  </div>

                  <button
                    className={styles.refreshButton}
                    onClick={() => loadHistory(true)}
                    disabled={refreshing}
                    title="Refresh"
                  >
                    <RefreshCw
                      size={17}
                      className={refreshing ? styles.spin : ""}
                    />
                  </button>
                </div>

                <div className={styles.modelList}>
                  {history.models.map((model) => {
                    const modelChecks = getChecks(model);
                    const warnings = modelChecks.filter(
                      (check) => check.status === "warning"
                    ).length;

                    return (
                      <button
                        key={model.id}
                        className={`${styles.modelRow} ${
                          selectedModel?.id === model.id
                            ? styles.modelRowActive
                            : ""
                        }`}
                        onClick={() =>
                          setSelectedId(model.id)
                        }
                      >
                        <span className={styles.modelLogo}>
                          <GitBranch size={17} />
                        </span>

                        <span className={styles.modelMain}>
                          <span className={styles.modelTitle}>
                            <strong>{model.model_name}</strong>
                            {warnings === 0 ? (
                              <span className={styles.passPill}>
                                AUDITED
                              </span>
                            ) : (
                              <span className={styles.reviewPill}>
                                REVIEW
                              </span>
                            )}
                          </span>

                          <span className={styles.modelMeta}>
                            {model.problem_type} · target{" "}
                            <b>{model.target_column}</b>
                          </span>

                          <span className={styles.modelTime}>
                            {formatDate(model.created_at)}
                          </span>
                        </span>

                        <span className={styles.metricMini}>
                          <span>Metrics</span>
                          <strong>
                            {metricEntries(model.metrics).length}
                          </strong>
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {selectedModel ? (
                <div className={styles.detailPanel}>
                  <div className={styles.detailHeader}>
                    <div>
                      <span className={styles.panelEyebrow}>
                        GOVERNANCE RECORD
                      </span>
                      <h2>{selectedModel.model_name}</h2>
                      <p>{selectedModel.model_id}</p>
                    </div>

                    <span className={styles.registryPill}>
                      <CheckCircle2 size={14} />
                      REGISTERED
                    </span>
                  </div>

                  <div className={styles.modelMetaGrid}>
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
                      <span>Training rows</span>
                      <strong>
                        {selectedModel.training_rows.toLocaleString()}
                      </strong>
                    </div>
                    <div>
                      <span>Testing rows</span>
                      <strong>
                        {selectedModel.testing_rows.toLocaleString()}
                      </strong>
                    </div>
                  </div>

                  <section className={styles.section}>
                    <div className={styles.sectionTitle}>
                      <ShieldCheck size={15} />
                      Training audit
                    </div>

                    <div className={styles.checkList}>
                      {checks.map((check) => (
                        <article
                          key={check.title}
                          className={`${styles.checkRow} ${
                            check.status === "warning"
                              ? styles.checkWarning
                              : check.status === "pass"
                              ? styles.checkPass
                              : styles.checkInfo
                          }`}
                        >
                          <span className={styles.checkIcon}>
                            {statusIcon(check.status)}
                          </span>

                          <div>
                            <strong>{check.title}</strong>
                            <p>{check.detail}</p>
                          </div>

                          <span className={styles.checkLabel}>
                            {check.status === "pass"
                              ? "PASS"
                              : check.status === "warning"
                              ? "REVIEW"
                              : "RECORDED"}
                          </span>
                        </article>
                      ))}
                    </div>
                  </section>

                  <section className={styles.section}>
                    <div className={styles.sectionTitle}>
                      <Target size={15} />
                      Evaluation metrics
                    </div>

                    {metricEntries(selectedModel.metrics).length ? (
                      <div className={styles.metricGrid}>
                        {metricEntries(selectedModel.metrics).map(
                          ([key, value]) => (
                            <div
                              className={styles.metricCard}
                              key={key}
                            >
                              <span>{metricLabel(key)}</span>
                              <strong>
                                {formatMetric(value)}
                              </strong>
                            </div>
                          )
                        )}
                      </div>
                    ) : (
                      <div className={styles.noData}>
                        No evaluation metrics were recorded.
                      </div>
                    )}
                  </section>

                  <section className={styles.section}>
                    <div className={styles.sectionTitle}>
                      <FileCheck2 size={15} />
                      Feature controls
                    </div>

                    <div className={styles.controlGrid}>
                      <div className={styles.controlCard}>
                        <span>Usable features</span>
                        <strong>
                          {selectedModel.feature_audit?.usable_features
                            ?.length ?? 0}
                        </strong>
                      </div>

                      <div className={styles.controlCard}>
                        <span>Excluded features</span>
                        <strong>
                          {selectedModel.feature_audit?.excluded_features
                            ?.length ?? 0}
                        </strong>
                      </div>

                      <div className={styles.controlCard}>
                        <span>Identifier columns</span>
                        <strong>
                          {selectedModel.feature_audit?.identifier_columns
                            ?.length ?? 0}
                        </strong>
                      </div>

                      <div className={styles.controlCard}>
                        <span>Potential leakage</span>
                        <strong>
                          {selectedModel.feature_audit
                            ?.potential_leakage_columns?.length ?? 0}
                        </strong>
                      </div>
                    </div>
                  </section>

                  <div className={styles.groundingNote}>
                    <ShieldCheck size={16} />
                    <div>
                      <strong>Grounded governance record</strong>
                      <p>
                        This page reports metadata saved during model
                        training. It does not invent a model-quality
                        score or replace statistical evaluation.
                      </p>
                    </div>
                  </div>
                </div>
              ) : (
                <div className={styles.emptyDetail}>
                  <ShieldCheck size={32} />
                  <h2>Select a model</h2>
                  <p>
                    Choose a registered training run to inspect its
                    governance record.
                  </p>
                </div>
              )}
            </section>
          </>
        ) : (
          <div className={styles.emptyDetail}>
            <ShieldCheck size={35} />
            <h2>No registered models</h2>
            <p>
              Train a model in Model Lab first. Its training metadata
              will appear here automatically.
            </p>
          </div>
        )}
      </div>
    </main>
  );
}
