"use client";

import { useEffect, useMemo, useState } from "react";
import {
  ArrowLeft,
  BrainCircuit,
  CheckCircle2,
  Loader2,
  Play,
  Sparkles,
  Target,
  TrendingDown,
  TrendingUp,
  WandSparkles,
} from "lucide-react";
import { useRouter } from "next/navigation";
import styles from "./decision.module.css";
import { getAuthHeaders } from "@/lib/auth";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type ColumnInfo = {
  name: string;
  type?: string;
  dtype?: string;
  missing: number;
  unique_values: number;
};

type MLInfo = {
  dataset_id: number;
  dataset_name: string;
  numeric_columns: string[];
  categorical_columns: string[];
  date_columns?: string[];
  columns_info: ColumnInfo[];
};

type ModelRecord = {
  model_id: string;
  model_name: string;
  problem_type: string;
  target_column: string;
  metrics: Record<string, number | null>;
  feature_audit: {
    usable_features: string[];
    excluded_features: string[];
    identifier_columns: string[];
    potential_leakage_columns: string[];
    date_columns: string[];
  };
  created_at: string | null;
};

type HistoryResponse = {
  models: ModelRecord[];
  detail?: string;
};

type ParseChange = {
  feature: string;
  operation: "set" | "percentage";
  change_percent: number | null;
  old_value: unknown;
  new_value: unknown;
};

type ParseResponse = {
  changes: ParseChange[];
  parser: string;
  message: string;
};

type PredictionResponse = {
  prediction: number | string;
  model_name: string;
  model_id: string;
};

type Explanation = {
  top_features: Array<{
    feature: string;
    shap_value: number;
    impact: number;
    direction: "positive" | "negative" | "neutral";
  }>;
};

type ExplanationResponse = {
  prediction: number | string;
  explanation: Explanation;
};

function exampleValue(
  feature: string,
  type: string
): string {
  const name = feature.toLowerCase();

  if (type === "date") {
    return "2026-01-15";
  }

  if (type === "numeric") {
    if (name.includes("units")) return "10";
    if (name.includes("unit_price")) return "400";
    if (name.includes("discount")) return "0.1";
    if (name === "sales") return "5000";
    if (name === "cost") return "3000";
    if (name.includes("customer_satisfaction")) return "4.5";
    if (name.includes("delivery_days")) return "3";
    return "0";
  }

  if (name.includes("region")) return "North";
  if (name.includes("category")) return "Electronics";
  if (name.includes("customer_segment")) return "Consumer";
  if (name.includes("sales_channel")) return "Online";
  if (name.includes("high_value_order")) return "Yes";

  return "";
}

function prettyFeature(feature: string) {
  return feature
    .replace(/_/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function numericValue(value: unknown): number | null {
  if (typeof value === "number") return value;
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function formatNumber(value: unknown) {
  const parsed = numericValue(value);

  if (parsed === null) {
    return String(value ?? "—");
  }

  return parsed.toLocaleString(undefined, {
    maximumFractionDigits: 2,
  });
}

export default function DecisionSimulatorPage() {
  const router = useRouter();

  const [datasetId, setDatasetId] = useState<number | null>(null);
  const [info, setInfo] = useState<MLInfo | null>(null);
  const [model, setModel] = useState<ModelRecord | null>(null);
  const [baseline, setBaseline] = useState<Record<string, unknown>>({});
  const [scenario, setScenario] = useState<Record<string, unknown>>({});
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const [parseResult, setParseResult] =
    useState<ParseResponse | null>(null);
  const [baselinePrediction, setBaselinePrediction] =
    useState<PredictionResponse | null>(null);
  const [scenarioPrediction, setScenarioPrediction] =
    useState<PredictionResponse | null>(null);
  const [explanation, setExplanation] =
    useState<ExplanationResponse | null>(null);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const id = Number(params.get("id"));

    if (!id || Number.isNaN(id)) {
      setError("No valid dataset ID was provided.");
      setLoading(false);
      return;
    }

    setDatasetId(id);
  }, []);

  useEffect(() => {
    if (!datasetId) return;

    async function load() {
      try {
        setLoading(true);
        setError("");

        const [infoResponse, historyResponse] =
          await Promise.all([
            fetch(`${API_BASE}/datasets/${datasetId}/ml/info`, {
              headers: getAuthHeaders(),
            }),
            fetch(`${API_BASE}/datasets/${datasetId}/ml/history`, {
              headers: getAuthHeaders(),
            }),
          ]);

        const infoData = await infoResponse.json();
        const historyData: HistoryResponse =
          await historyResponse.json();

        if (!infoResponse.ok) {
          throw new Error(
            infoData?.detail || "Unable to load dataset information."
          );
        }

        if (!historyResponse.ok) {
          throw new Error(
            historyData?.detail ||
              "No trained model history is available."
          );
        }

        setInfo(infoData);

        const profitModel =
          historyData.models?.find(
            (item) =>
              item.target_column.toLowerCase() === "profit" &&
              item.problem_type === "regression"
          ) || historyData.models?.[0];

        if (!profitModel) {
          throw new Error(
            "No trained model was found. Train a model in Model Lab first."
          );
        }

        setModel(profitModel);

        const audit = profitModel.feature_audit;
        const blocked = new Set([
          profitModel.target_column,
          ...audit.identifier_columns,
          ...audit.potential_leakage_columns,
        ]);

        const usable = audit.usable_features.filter(
          (feature) => !blocked.has(feature)
        );

        const defaults: Record<string, unknown> = {};

        for (const feature of usable) {
          const column = infoData.columns_info.find(
            (item: ColumnInfo) => item.name === feature
          );

          const type =
            audit.date_columns.includes(feature)
              ? "date"
              : column?.type ||
                (infoData.numeric_columns.includes(feature)
                  ? "numeric"
                  : "categorical");

          const value = exampleValue(feature, type);

          if (value !== "") {
            defaults[feature] =
              type === "numeric" ? Number(value) : value;
          }
        }

        setBaseline(defaults);
        setScenario({ ...defaults });
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Unable to load the decision simulator."
        );
      } finally {
        setLoading(false);
      }
    }

    load();
  }, [datasetId]);

  const editableFeatures = useMemo(
    () => Object.keys(baseline),
    [baseline]
  );

  async function predict(
    features: Record<string, unknown>
  ): Promise<PredictionResponse> {
    if (!datasetId || !model) {
      throw new Error("No trained model is selected.");
    }

    const response = await fetch(
      `${API_BASE}/datasets/${datasetId}/ml/predict`,
      {
        method: "POST",
        headers: {
          ...getAuthHeaders(),
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model_id: model.model_id,
          features,
        }),
      }
    );

    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        data?.detail?.message ||
          data?.detail ||
          "Prediction failed."
      );
    }

    return data;
  }

  async function explain(
    features: Record<string, unknown>
  ): Promise<ExplanationResponse> {
    if (!datasetId || !model) {
      throw new Error("No trained model is selected.");
    }

    const response = await fetch(
      `${API_BASE}/datasets/${datasetId}/ml/predict/explain`,
      {
        method: "POST",
        headers: {
          ...getAuthHeaders(),
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model_id: model.model_id,
          features,
        }),
      }
    );

    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        data?.detail?.message ||
          data?.detail ||
          "SHAP explanation failed."
      );
    }

    return data;
  }

  async function runScenario() {
    if (!datasetId || !model || !question.trim()) return;

    try {
      setRunning(true);
      setError("");
      setParseResult(null);
      setBaselinePrediction(null);
      setScenarioPrediction(null);
      setExplanation(null);

      const parseResponse = await fetch(
        `${API_BASE}/datasets/${datasetId}/decision/parse`,
        {
          method: "POST",
          headers: {
            ...getAuthHeaders(),
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            question,
            baseline_features: baseline,
          }),
        }
      );

      const parsed: ParseResponse = await parseResponse.json();

      if (!parseResponse.ok) {
        throw new Error(
          (parsed as unknown as { detail?: string })?.detail ||
            "Unable to parse the scenario."
        );
      }

      if (!parsed.changes?.length) {
        throw new Error(
          "I could not identify a supported feature change. Try: “increase units by 20% and reduce discount by 5%”."
        );
      }

      const nextScenario = { ...baseline };

      for (const change of parsed.changes) {
        if (change.operation === "percentage") {
          const oldNumber = numericValue(
            baseline[change.feature]
          );

          const percent = numericValue(
            change.change_percent
          );

          if (oldNumber === null || percent === null) {
            continue;
          }

          nextScenario[change.feature] =
            oldNumber * (1 + percent / 100);
        } else {
          nextScenario[change.feature] = change.new_value;
        }
      }

      setScenario(nextScenario);
      setParseResult(parsed);

      const [
        reference,
        prediction,
        scenarioExplanation,
      ] = await Promise.all([
        predict(baseline),
        predict(nextScenario),
        explain(nextScenario),
      ]);

      setBaselinePrediction(reference);
      setScenarioPrediction(prediction);
      setExplanation(scenarioExplanation);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to run the decision simulation."
      );
    } finally {
      setRunning(false);
    }
  }

  function reset() {
    setScenario({ ...baseline });
    setQuestion("");
    setParseResult(null);
    setBaselinePrediction(null);
    setScenarioPrediction(null);
    setExplanation(null);
    setError("");
  }

  const referenceNumber =
    numericValue(baselinePrediction?.prediction);

  const scenarioNumber =
    numericValue(scenarioPrediction?.prediction);

  const change =
    referenceNumber !== null && scenarioNumber !== null
      ? scenarioNumber - referenceNumber
      : null;

  const changePercent =
    referenceNumber !== null &&
    scenarioNumber !== null &&
    referenceNumber !== 0
      ? (change! / referenceNumber) * 100
      : null;

  if (loading) {
    return (
      <main className={styles.loadingPage}>
        <div className={styles.loadingOrb}>
          <BrainCircuit size={28} />
        </div>
        <strong>Loading Decision Simulator</strong>
        <span>Connecting the trained model to AegisAI.</span>
      </main>
    );
  }

  if (error && !info) {
    return (
      <main className={styles.loadingPage}>
        <div className={styles.errorCard}>
          <TriangleAlertIcon />
          <strong>{error}</strong>
          <button onClick={() => router.back()}>
            <ArrowLeft size={15} />
            Back
          </button>
        </div>
      </main>
    );
  }

  return (
    <main className={styles.page}>
      <header className={styles.header}>
        <button
          className={styles.backButton}
          onClick={() => router.back()}
        >
          <ArrowLeft size={16} />
          Model Lab
        </button>

        <div className={styles.headerTitle}>
          <span>07 / DECISION INTELLIGENCE</span>
          <strong>AI Decision Simulator</strong>
        </div>

        <div className={styles.grounded}>
          <CheckCircle2 size={14} />
          GROUNDED MODEL
        </div>
      </header>

      <section className={styles.hero}>
        <div>
          <div className={styles.eyebrow}>NATURAL-LANGUAGE SCENARIOS</div>
          <h1>
            Ask what happens
            <br />
            <span>before you change it.</span>
          </h1>
          <p>
            Describe a business scenario in plain language. AegisAI
            converts it into validated feature changes, runs the saved
            model, and explains the resulting prediction with SHAP.
          </p>
        </div>

        <div className={styles.modelCard}>
          <Target size={20} />
          <div>
            <span>ACTIVE MODEL</span>
            <strong>{model?.model_name || "Regression model"}</strong>
            <small>
              Target: {model?.target_column || "—"}
            </small>
          </div>
        </div>
      </section>

      <section className={styles.workspace}>
        <div className={styles.promptPanel}>
          <div className={styles.sectionLabel}>
            <WandSparkles size={15} />
            SCENARIO PROMPT
          </div>

          <h2>Describe the change.</h2>
          <p>
            Use percentages or direct values. Example:
            “Increase units by 20%, reduce discount by 5%, and set
            unit price to 500.”
          </p>

          <textarea
            value={question}
            onChange={(event) =>
              setQuestion(event.target.value)
            }
            placeholder="What if I increase units by 20% and reduce discount to 5%?"
            rows={5}
          />

          <div className={styles.examples}>
            {[
              "Increase units by 20% and reduce discount to 5%.",
              "Set unit price to 500 and sales to 8000.",
              "Increase units by 30% and set cost to 2500.",
            ].map((example) => (
              <button
                key={example}
                onClick={() => setQuestion(example)}
              >
                {example}
              </button>
            ))}
          </div>

          <button
            className={styles.runButton}
            onClick={runScenario}
            disabled={running || !question.trim()}
          >
            {running ? (
              <Loader2 className={styles.spin} size={17} />
            ) : (
              <Play size={16} />
            )}
            {running
              ? "Running grounded simulation..."
              : "Run AI decision simulation"}
          </button>

          {error && (
            <div className={styles.errorMessage}>
              {error}
            </div>
          )}
        </div>

        <div className={styles.resultPanel}>
          <div className={styles.sectionLabel}>
            <Sparkles size={15} />
            DECISION OUTPUT
          </div>

          {!scenarioPrediction ? (
            <div className={styles.emptyState}>
              <BrainCircuit size={30} />
              <strong>Waiting for a scenario</strong>
              <span>
                Your prediction and feature impact will appear here.
              </span>
            </div>
          ) : (
            <>
              <div className={styles.predictionCard}>
                <span>SCENARIO PREDICTION</span>
                <strong>
                  {formatNumber(
                    scenarioPrediction.prediction
                  )}
                </strong>
                <small>
                  {scenarioPrediction.model_name} · verified model output
                </small>
              </div>

              <div className={styles.metricGrid}>
                <div>
                  <span>REFERENCE</span>
                  <strong>
                    {formatNumber(
                      baselinePrediction?.prediction
                    )}
                  </strong>
                </div>

                <div>
                  <span>CHANGE</span>
                  <strong
                    className={
                      change !== null && change >= 0
                        ? styles.positive
                        : styles.negative
                    }
                  >
                    {change === null
                      ? "—"
                      : `${change >= 0 ? "+" : ""}${formatNumber(
                          change
                        )}`}
                  </strong>
                  <small>
                    {changePercent === null
                      ? ""
                      : `${changePercent >= 0 ? "+" : ""}${changePercent.toFixed(
                          1
                        )}% vs reference`}
                  </small>
                </div>
              </div>

              {parseResult && (
                <div className={styles.changesCard}>
                  <div className={styles.cardHeading}>
                    <span>PARSED SCENARIO</span>
                    <em>
                      {parseResult.parser === "gemini_structured"
                        ? "Gemini parser"
                        : "Local parser"}
                    </em>
                  </div>

                  {parseResult.changes.map((item) => (
                    <div
                      className={styles.changeRow}
                      key={item.feature}
                    >
                      <span>{prettyFeature(item.feature)}</span>
                      <strong>
                        {formatNumber(item.old_value)}
                        <b>→</b>
                        {formatNumber(
                          scenario[item.feature]
                        )}
                      </strong>
                    </div>
                  ))}
                </div>
              )}

              {explanation?.explanation?.top_features?.length ? (
                <div className={styles.shapCard}>
                  <div className={styles.cardHeading}>
                    <span>WHY THIS PREDICTION?</span>
                    <em>
                      {explanation.explanation.top_features.length} drivers
                    </em>
                  </div>

                  {explanation.explanation.top_features
                    .slice(0, 6)
                    .map((feature) => (
                      <div
                        className={styles.driver}
                        key={`${feature.feature}-${feature.shap_value}`}
                      >
                        <div>
                          <span>
                            {prettyFeature(feature.feature)}
                          </span>
                          {feature.direction === "positive" ? (
                            <TrendingUp size={14} />
                          ) : (
                            <TrendingDown size={14} />
                          )}
                        </div>
                        <strong
                          className={
                            feature.direction === "positive"
                              ? styles.positive
                              : styles.negative
                          }
                        >
                          {feature.shap_value >= 0 ? "+" : ""}
                          {formatNumber(feature.shap_value)}
                        </strong>
                      </div>
                    ))}
                </div>
              ) : null}
            </>
          )}
        </div>
      </section>

      <section className={styles.audit}>
        <div>
          <CheckCircle2 size={17} />
          <strong>Grounded simulation</strong>
        </div>
        <p>
          Natural language is used only to extract scenario changes.
          The numerical prediction comes from the saved preprocessing
          pipeline and trained ML model. The target, identifiers, and
          potential leakage columns remain protected.
        </p>
      </section>

      <section className={styles.footerControls}>
        <div>
          <span>EDITABLE MODEL FEATURES</span>
          <strong>{editableFeatures.length}</strong>
        </div>

        <button onClick={reset}>
          Reset scenario
        </button>
      </section>
    </main>
  );
}

function TriangleAlertIcon() {
  return (
    <div className={styles.alertIcon}>
      <span>!</span>
    </div>
  );
}
