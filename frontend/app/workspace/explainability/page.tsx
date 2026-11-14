"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  BrainCircuit,
  CheckCircle2,
  CircleHelp,
  LoaderCircle,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import styles from "./explainability.module.css";
import { getAuthHeaders } from "@/lib/auth";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type MetricMap = Record<string, number | string | null>;

type ModelRecord = {
  id: number;
  model_id: string;
  model_name: string;
  problem_type: string;
  target_column: string;
  metrics?: MetricMap;
  created_at?: string;
};

type HistoryResponse = {
  dataset_id: number;
  dataset_name: string;
  count: number;
  models: ModelRecord[];
};

type Contribution = {
  feature: string;
  shap_value: number;
  impact: number;
  direction: string;
};

type Explanation = {
  model_name: string;
  prediction: number;
  base_value: number;
  feature_count: number;
  background_rows: number;
  top_features: Contribution[];
  all_features: Contribution[];
};

type ExplainResponse = {
  dataset_id: number;
  dataset_name: string;
  status: string;
  model_id: string;
  model_name: string;
  prediction: number | string;
  features_used: Record<string, unknown>;
  model_features_used: Record<string, unknown>;
  expected_model_columns: string[];
  explanation: Explanation;
};

const DEFAULT_FEATURES: Record<string, string> = {
  Region: "East",
  Category: "Electronics",
  Customer_Segment: "Corporate",
  Sales_Channel: "Online",
  Units: "5",
  Unit_Price: "100",
  Discount: "0.05",
  Sales: "475",
  Cost: "300",
  Customer_Satisfaction: "4.5",
  Delivery_Days: "3",
  High_Value_Order: "Yes",
  Order_Date: "2026-09-15",
};

const NUMERIC_FIELDS = new Set([
  "Units",
  "Unit_Price",
  "Discount",
  "Sales",
  "Cost",
  "Customer_Satisfaction",
  "Delivery_Days",
]);

function formatNumber(value: unknown, digits = 2): string {
  const number = typeof value === "number" ? value : Number(value);

  return Number.isFinite(number)
    ? number.toLocaleString(undefined, {
        maximumFractionDigits: digits,
      })
    : "—";
}

function humanizeFeature(name: string): string {
  return name
    .replace(/^numeric__/, "")
    .replace(/^categorical__/, "")
    .replaceAll("__", " · ")
    .replaceAll("_", " ");
}

export default function ExplainabilityPage() {
  const searchParams = useSearchParams();
  const datasetId = searchParams.get("id") || "24";

  const [history, setHistory] =
    useState<HistoryResponse | null>(null);

  const [selectedModelId, setSelectedModelId] = useState("");
  const [features, setFeatures] = useState({
    ...DEFAULT_FEATURES,
  });

  const [result, setResult] =
    useState<ExplainResponse | null>(null);

  const [loadingModels, setLoadingModels] = useState(true);
  const [explaining, setExplaining] = useState(false);
  const [error, setError] = useState("");
  const [showAll, setShowAll] = useState(false);

  const selectedModel = useMemo(
    () =>
      history?.models.find(
        (model) => model.model_id === selectedModelId,
      ),
    [history, selectedModelId],
  );

  const loadModels = useCallback(async () => {
    setLoadingModels(true);
    setError("");

    try {
      const response = await fetch(
        `${API_BASE}/datasets/${encodeURIComponent(
          datasetId,
        )}/ml/history`,
        { cache: "no-store", headers: getAuthHeaders() },
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Unable to load saved models for this dataset.",
        );
      }

      const payload = data as HistoryResponse;

      setHistory(payload);

      setSelectedModelId((current) =>
        current &&
        payload.models.some(
          (model) => model.model_id === current,
        )
          ? current
          : payload.models[0]?.model_id || "",
      );

      setResult(null);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to load saved models.",
      );
    } finally {
      setLoadingModels(false);
    }
  }, [datasetId]);

  useEffect(() => {
    void loadModels();
  }, [loadModels]);

  const updateFeature = (key: string, value: string) => {
    setFeatures((current) => ({
      ...current,
      [key]: value,
    }));
  };

  const runExplanation = async () => {
    if (!selectedModelId) {
      setError("Train a model first, then select it here.");
      return;
    }

    setExplaining(true);
    setError("");
    setResult(null);

    const parsedFeatures: Record<string, unknown> = {};

    for (const [key, value] of Object.entries(features)) {
      if (!value.trim()) continue;

      if (key === "Order_Date") {
        parsedFeatures[key] = value;
      } else if (NUMERIC_FIELDS.has(key)) {
        const number = Number(value);

        parsedFeatures[key] = Number.isFinite(number)
          ? number
          : value;
      } else {
        parsedFeatures[key] = value;
      }
    }

    try {
      const response = await fetch(
        `${API_BASE}/datasets/${encodeURIComponent(
          datasetId,
        )}/ml/predict/explain`,
        {
          method: "POST",
          headers: {
            ...getAuthHeaders(),
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model_id: selectedModelId,
            features: parsedFeatures,
          }),
        },
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : data.detail?.message ||
                "The explanation request failed.",
        );
      }

      if (!data.explanation) {
        throw new Error(
          "The API returned a prediction but no SHAP explanation.",
        );
      }

      setResult(data as ExplainResponse);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to generate explanation.",
      );
    } finally {
      setExplaining(false);
    }
  };

  const contributions = useMemo(() => {
    const items =
      showAll && result?.explanation.all_features?.length
        ? result.explanation.all_features
        : result?.explanation.top_features || [];

    return [...items].sort(
      (a, b) =>
        Math.abs(b.shap_value) - Math.abs(a.shap_value),
    );
  }, [result, showAll]);

  const maxImpact = Math.max(
    1,
    ...contributions.map((item) =>
      Math.abs(item.shap_value),
    ),
  );

  return (
    <main className={styles.page}>
      <div className={styles.ambient} aria-hidden="true" />

      <header className={styles.topbar}>
        <Link
          href={`/workspace/models?id=${datasetId}`}
          className={styles.backLink}
        >
          <ArrowLeft size={16} />
          <span>Back to Model Lab</span>
        </Link>

        <div className={styles.topbarRight}>
          <span className={styles.statusDot} />
          Explainability workspace
          <span className={styles.version}>XAI / 01</span>
        </div>
      </header>

      <section className={styles.hero}>
        <div className={styles.heroCopy}>
          <div className={styles.eyebrow}>
            <BrainCircuit size={15} />
            MODEL INTERPRETABILITY
          </div>

          <h1>
            See inside
            <br />
            <span>the prediction.</span>
          </h1>

          <p>
            Explore the forces behind a model output. AegisAI
            uses SHAP contributions from your saved model to
            show which encoded features moved this prediction
            above or below its baseline.
          </p>

          <div className={styles.heroMeta}>
            <span>
              <ShieldCheck size={14} />
              Model-grounded
            </span>
            <span>
              <Activity size={14} />
              Local explanation
            </span>
          </div>
        </div>

        <div className={styles.heroArt} aria-hidden="true">
          <div
            className={`${styles.orbit} ${styles.orbitOne}`}
          />
          <div
            className={`${styles.orbit} ${styles.orbitTwo}`}
          />
          <div
            className={`${styles.orbit} ${styles.orbitThree}`}
          />

          <div className={styles.core}>
            <BrainCircuit size={42} strokeWidth={1.3} />
          </div>

          <span
            className={`${styles.signal} ${styles.signalOne}`}
          />
          <span
            className={`${styles.signal} ${styles.signalTwo}`}
          />
          <span
            className={`${styles.signal} ${styles.signalThree}`}
          />

          <div className={styles.artLabel}>
            FEATURE SIGNALS / SHAP
          </div>
        </div>
      </section>

      <section className={styles.datasetBar}>
        <div>
          <span className={styles.microLabel}>
            ACTIVE DATASET
          </span>
          <strong>
            {history?.dataset_name || `Dataset ${datasetId}`}
          </strong>
        </div>

        <div>
          <span className={styles.microLabel}>
            SAVED MODELS
          </span>
          <strong>
            {loadingModels ? "Loading…" : history?.count ?? 0}
          </strong>
        </div>

        <div>
          <span className={styles.microLabel}>
            EXPLANATION METHOD
          </span>
          <strong>SHAP values</strong>
        </div>

        <button
          className={styles.refreshButton}
          onClick={() => void loadModels()}
          disabled={loadingModels}
        >
          <RefreshCw
            size={15}
            className={loadingModels ? styles.spin : ""}
          />
          Refresh
        </button>
      </section>

      {error && (
        <div className={styles.errorBanner} role="alert">
          <CircleHelp size={18} />
          <div>
            <strong>We couldn't complete that step.</strong>
            <p>{error}</p>
          </div>
        </div>
      )}

      <section className={styles.workGrid}>
        <aside className={styles.controlPanel}>
          <div className={styles.sectionKicker}>
            01 / CONFIGURE
          </div>

          <h2>Choose a model</h2>

          <p className={styles.panelIntro}>
            Select a saved model and provide one row of feature
            values to explain.
          </p>

          <label
            className={styles.fieldLabel}
            htmlFor="model-select"
          >
            Saved model
          </label>

          <select
            id="model-select"
            className={styles.select}
            value={selectedModelId}
            onChange={(event) => {
              setSelectedModelId(event.target.value);
              setResult(null);
            }}
            disabled={
              loadingModels || !history?.models.length
            }
          >
            {!history?.models.length && (
              <option value="">No saved models found</option>
            )}

            {history?.models.map((model) => (
              <option
                key={model.model_id}
                value={model.model_id}
              >
                {model.model_name} · {model.target_column}
              </option>
            ))}
          </select>

          {selectedModel && (
            <div className={styles.modelInfo}>
              <span className={styles.modelBadge}>
                {selectedModel.problem_type}
              </span>

              <div>
                <span>Prediction target</span>
                <strong>{selectedModel.target_column}</strong>
              </div>

              <div className={styles.modelId}>
                <span>Model ID</span>
                <code>{selectedModel.model_id}</code>
              </div>
            </div>
          )}

          <div className={styles.formDivider} />

          <div className={styles.formHeading}>
            <div>
              <span className={styles.sectionKicker}>
                02 / INPUT
              </span>
              <h3>Example record</h3>
            </div>

            <button
              type="button"
              className={styles.resetButton}
              onClick={() => {
                setFeatures({ ...DEFAULT_FEATURES });
                setResult(null);
              }}
            >
              Reset
            </button>
          </div>

          <p className={styles.smallNote}>
            These sample fields match the sales dataset used
            during our API test. Adjust them to a row compatible
            with your selected model.
          </p>

          <div className={styles.inputGrid}>
            {Object.entries(features).map(([key, value]) => (
              <label
                key={key}
                className={styles.inputField}
              >
                <span>{key.replaceAll("_", " ")}</span>

                <input
                  value={value}
                  onChange={(event) =>
                    updateFeature(key, event.target.value)
                  }
                  aria-label={key}
                  type={
                    key === "Order_Date"
                      ? "date"
                      : NUMERIC_FIELDS.has(key)
                        ? "number"
                        : "text"
                  }
                  step={
                    key === "Discount" ||
                    key === "Customer_Satisfaction" ||
                    key === "Unit_Price"
                      ? "any"
                      : "1"
                  }
                />
              </label>
            ))}
          </div>

          <button
            className={styles.runButton}
            onClick={() => void runExplanation()}
            disabled={
              explaining ||
              loadingModels ||
              !selectedModelId
            }
          >
            {explaining ? (
              <LoaderCircle
                size={17}
                className={styles.spin}
              />
            ) : (
              <Sparkles size={17} />
            )}

            {explaining
              ? "Calculating explanation…"
              : "Explain this prediction"}

            {!explaining && <ArrowRight size={16} />}
          </button>

          {!loadingModels && !history?.models.length && (
            <p className={styles.emptyHint}>
              No trained models were found for this dataset.
              Train a model in Model Lab, then refresh.
            </p>
          )}
        </aside>

        <div className={styles.resultsColumn}>
          {!result && !explaining && (
            <div className={styles.emptyState}>
              <div className={styles.emptyIcon}>
                <Sparkles size={25} />
              </div>

              <span className={styles.sectionKicker}>
                YOUR EXPLANATION, VISUALIZED
              </span>

              <h2>Every prediction has a story.</h2>

              <p>
                Choose a saved model, review the example
                features, and run an explanation. SHAP will
                attribute the prediction to individual
                transformed features relative to a background
                baseline.
              </p>

              <div className={styles.emptySteps}>
                <span><i>1</i>Select a model</span>
                <span><i>2</i>Review feature values</span>
                <span><i>3</i>Inspect contribution signals</span>
              </div>
            </div>
          )}

          {explaining && (
            <div className={styles.loadingState}>
              <div className={styles.loadingOrb}>
                <BrainCircuit size={30} />
              </div>

              <h2>Reading the model signals</h2>

              <p>
                Generating the prediction and calculating
                feature contributions…
              </p>

              <div className={styles.loadingTrack}>
                <span />
              </div>
            </div>
          )}

          {result && !explaining && (
            <>
              <div className={styles.resultHeader}>
                <div>
                  <div className={styles.sectionKicker}>
                    03 / RESULT
                  </div>

                  <h2>Prediction breakdown</h2>

                  <p>
                    Calculated from the saved model and submitted
                    feature values.
                  </p>
                </div>

                <span className={styles.completedBadge}>
                  <CheckCircle2 size={14} />
                  Completed
                </span>
              </div>

              <div className={styles.metricGrid}>
                <article
                  className={`${styles.metricCard} ${styles.primaryMetric}`}
                >
                  <span>MODEL PREDICTION</span>
                  <strong>
                    {formatNumber(result.explanation.prediction)}
                  </strong>
                  <small>
                    {selectedModel?.target_column || "Target value"}
                  </small>
                </article>

                <article className={styles.metricCard}>
                  <span>BASELINE VALUE</span>
                  <strong>
                    {formatNumber(result.explanation.base_value)}
                  </strong>
                  <small>SHAP reference output</small>
                </article>

                <article className={styles.metricCard}>
                  <span>ENCODED FEATURES</span>
                  <strong>
                    {formatNumber(
                      result.explanation.feature_count,
                      0,
                    )}
                  </strong>
                  <small>After preprocessing</small>
                </article>
              </div>

              <section className={styles.contributionPanel}>
                <div className={styles.chartHeader}>
                  <div>
                    <span className={styles.sectionKicker}>
                      FEATURE CONTRIBUTIONS
                    </span>
                    <h3>What moved the result?</h3>
                  </div>

                  <div className={styles.legend}>
                    <span>
                      <i className={styles.positiveDot} />
                      Pushes higher
                    </span>
                    <span>
                      <i className={styles.negativeDot} />
                      Pushes lower
                    </span>
                  </div>
                </div>

                <p className={styles.chartDescription}>
                  Bars show each feature's signed SHAP value.
                  Positive values push the model output higher;
                  negative values push it lower, relative to the
                  SHAP baseline.
                </p>

                <div className={styles.contributionList}>
                  {contributions.map((item) => {
                    const positive = item.shap_value >= 0;

                    const width = `${Math.max(
                      1.5,
                      (Math.abs(item.shap_value) / maxImpact) *
                        100,
                    )}%`;

                    return (
                      <div
                        className={styles.contributionRow}
                        key={item.feature}
                      >
                        <div
                          className={styles.contributionName}
                          title={item.feature}
                        >
                          <span>
                            {humanizeFeature(item.feature)}
                          </span>
                          <small>{item.feature}</small>
                        </div>

                        <div className={styles.barTrack}>
                          <div className={styles.barCenter} />

                          <div
                            className={`${styles.contributionBar} ${
                              positive
                                ? styles.positiveBar
                                : styles.negativeBar
                            }`}
                            style={{
                              width,
                              ...(positive
                                ? { left: "50%" }
                                : { right: "50%" }),
                            }}
                          />
                        </div>

                        <strong
                          className={
                            positive
                              ? styles.positiveValue
                              : styles.negativeValue
                          }
                        >
                          {positive ? "+" : "−"}
                          {formatNumber(
                            Math.abs(item.shap_value),
                          )}
                        </strong>

                        <span className={styles.directionIcon}>
                          {positive ? (
                            <TrendingUp size={15} />
                          ) : (
                            <TrendingDown size={15} />
                          )}
                        </span>
                      </div>
                    );
                  })}
                </div>

                <button
                  className={styles.showAllButton}
                  onClick={() =>
                    setShowAll((value) => !value)
                  }
                >
                  {showAll
                    ? "Show top contributors"
                    : `View all ${
                        result.explanation.all_features?.length ||
                        result.explanation.feature_count
                      } contributions`}
                  <ArrowRight size={15} />
                </button>
              </section>

              <section className={styles.insightPanel}>
                <div className={styles.insightIcon}>
                  <Sparkles size={18} />
                </div>

                <div>
                  <span className={styles.sectionKicker}>
                    GROUNDED INTERPRETATION
                  </span>

                  <h3>How to read this result</h3>

                  <p>
                    The baseline is{" "}
                    {formatNumber(result.explanation.base_value)}
                    {" "}and the model output is{" "}
                    {formatNumber(result.explanation.prediction)}.
                    The largest positive contribution shown is{" "}
                    <strong>
                      {humanizeFeature(
                        [...result.explanation.top_features].sort(
                          (a, b) =>
                            b.shap_value - a.shap_value,
                        )[0]?.feature || "not available",
                      )}
                    </strong>
                    . Contributions describe model behavior,
                    not causation.
                  </p>

                  <small>
                    Background sample:{" "}
                    {formatNumber(
                      result.explanation.background_rows,
                      0,
                    )}{" "}
                    rows. Values are in the model output's scale.
                  </small>
                </div>
              </section>

              <div className={styles.methodNote}>
                <ShieldCheck size={17} />
                <span>
                  This explanation comes from the API's SHAP
                  output. It explains the selected model's
                  behavior for this input; it does not prove
                  that a feature caused the outcome.
                </span>
              </div>
            </>
          )}
        </div>
      </section>

      <footer className={styles.footer}>
        <span>AEGISAI / DECISION INTELLIGENCE</span>
        <span>
          INTERPRETABILITY · TRANSPARENCY · TRUST
        </span>
      </footer>
    </main>
  );
}