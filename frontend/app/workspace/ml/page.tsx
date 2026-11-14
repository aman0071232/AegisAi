"use client";

import { useEffect, useMemo, useState } from "react";
import {
  ArrowLeft,
  ArrowUpRight,
  BrainCircuit,
  CheckCircle2,
  ChevronDown,
  Database,
  Loader2,
  Play,
  ShieldAlert,
  Sparkles,
  Target,
  TrendingDown,
  TrendingUp,
  TriangleAlert,
} from "lucide-react";
import { useRouter } from "next/navigation";
import { getAuthHeaders } from "@/lib/auth";
import styles from "./ml.module.css";

const API_BASE = "http://127.0.0.1:8000";

type FeatureAudit = {
  target_column: string;
  features: Array<{
    name: string;
    type: string;
    status: string;
    reason: string;
    missing: number;
    unique_values: number;
    unique_ratio: number;
    potential_target_leakage?: boolean;
  }>;
  usable_features: string[];
  excluded_features: string[];
  identifier_columns: string[];
  date_columns: string[];
  potential_leakage_columns: string[];
};

type MLInfo = {
  dataset_id: number;
  dataset_name: string;
  rows: number;
  columns: number;
  numeric_columns: string[];
  categorical_columns: string[];
  columns_info: Array<{
    name: string;
    dtype?: string;
    type?: string;
    missing: number;
    unique_values: number;
  }>;
  target_candidates: Array<{
    name: string;
    type?: string;
    suggested_problem_type?: string;
    reason?: string;
  }>;
};

type ModelResult = {
  model_id: string;
  model_name: string;
  metrics: {
    accuracy?: number;
    f1_score?: number;
    roc_auc?: number | null;
    mae?: number;
    rmse?: number;
    r2_score?: number;
  };
  feature_importance: Array<{
    feature: string;
    importance: number;
  }>;
};

type TrainResponse = {
  status: string;
  problem_type: string;
  target_column: string;
  rows_used: number;
  training_rows: number;
  testing_rows: number;
  numeric_features: string[];
  categorical_features: string[];
  feature_audit: FeatureAudit;
  models: ModelResult[];
  best_model: ModelResult;
};

type SHAPFeature = {
  feature: string;
  shap_value: number;
  impact: number;
  direction: "positive" | "negative" | "neutral";
};

type SHAPResponse = {
  dataset_id: number;
  dataset_name: string;
  status: string;
  model_id: string;
  model_name: string;
  row_index: number;
  prediction: number | string;
  base_value: number;
  feature_count: number;
  top_features: SHAPFeature[];
  all_features: SHAPFeature[];
};


type PredictionResponse = {
  dataset_id: number;
  dataset_name: string;
  status: string;
  model_id: string;
  model_name: string;
  prediction: number | string;
  probabilities: number[] | null;
  classes: Array<number | string> | null;
  features_used: Record<string, unknown>;
  model_features_used: Record<string, unknown>;
  expected_model_columns: string[];
};

type WhatIfExplanation = {
  model_name: string;
  prediction: number;
  base_value: number;
  feature_count: number;
  background_rows: number;
  top_features: SHAPFeature[];
  all_features: SHAPFeature[];
};

type WhatIfExplanationResponse = {
  dataset_id: number;
  dataset_name: string;
  status: string;
  model_id: string;
  model_name: string;
  prediction: number | string;
  features_used: Record<string, unknown>;
  model_features_used: Record<string, unknown>;
  expected_model_columns: string[];
  explanation: WhatIfExplanation;
};

function formatNumber(
  value: number | undefined | null,
  digits = 2
) {
  if (
    value === undefined ||
    value === null ||
    Number.isNaN(value)
  ) {
    return "—";
  }

  return value.toLocaleString(undefined, {
    maximumFractionDigits: digits,
  });
}

function formatPrediction(
  value: number | string | null | undefined
) {
  if (
    value === undefined ||
    value === null
  ) {
    return "—";
  }

  if (
    typeof value === "number"
  ) {
    return formatNumber(value, 2);
  }

  return String(value);
}

function metricLabel(problemType: string) {
  return problemType === "classification"
    ? "F1"
    : "R²";
}

function metricValue(
  model: ModelResult,
  problemType: string
) {
  if (
    problemType === "classification"
  ) {
    return model.metrics.f1_score;
  }

  return model.metrics.r2_score;
}


function formatFeatureName(feature: string) {
  if (!feature) {
    return feature;
  }

  const cleanedFeature = feature
    .replace(/^numeric__/, "")
    .replace(/^categorical__/, "");

  const dateMatch = cleanedFeature.match(
    /^(.+)__(year|month|day|day_of_week|quarter)$/
  );

  if (dateMatch) {
    const columnName = dateMatch[1]
      .replace(/_/g, " ")
      .replace(/\b\w/g, (char) => char.toUpperCase());

    const datePartMap: Record<string, string> = {
      year: "Year",
      month: "Month",
      day: "Day",
      day_of_week: "Day of Week",
      quarter: "Quarter",
    };

    return `${columnName} — ${datePartMap[dateMatch[2]]}`;
  }

  const encodedMatch = cleanedFeature.match(
    /^(.+?)_(.+)$/
  );

  if (encodedMatch) {
    const columnName = encodedMatch[1]
      .replace(/_/g, " ")
      .replace(/\b\w/g, (char) => char.toUpperCase());

    const categoryValue = encodedMatch[2]
      .replace(/_/g, " ")
      .replace(/\b\w/g, (char) => char.toUpperCase());

    return `${columnName} — ${categoryValue}`;
  }

  return cleanedFeature
    .replace(/_/g, " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

function exampleValueForFeature(
  feature: string,
  type: string
) {
  const normalized = feature.toLowerCase();

  if (type === "date") {
    return "2026-01-15";
  }

  if (type === "numeric") {
    if (normalized.includes("units")) return "10";
    if (normalized.includes("unit_price")) return "250";
    if (normalized.includes("discount")) return "0.1";
    if (normalized === "sales") return "5000";
    if (normalized === "cost") return "3000";
    if (normalized.includes("customer_satisfaction")) return "4.5";
    if (normalized.includes("delivery_days")) return "3";
    return "0";
  }

  if (normalized.includes("region")) return "North";
  if (normalized.includes("category")) return "Electronics";
  if (normalized.includes("customer_segment")) return "Consumer";
  if (normalized.includes("sales_channel")) return "Online";
  if (normalized.includes("high_value_order")) return "Yes";

  return "";
}

export default function MLModelLab() {
  const router = useRouter();

  const [datasetId, setDatasetId] =
    useState<number | null>(null);

  const [info, setInfo] =
    useState<MLInfo | null>(null);

  const [targetColumn, setTargetColumn] =
    useState("");

  const [testSize, setTestSize] =
    useState(0.2);

  const [loading, setLoading] =
    useState(true);

  const [training, setTraining] =
    useState(false);

  const [error, setError] =
    useState("");

  const [result, setResult] =
    useState<TrainResponse | null>(null);

  // ============================================================
  // SHAP STATE
  // ============================================================

  const [selectedModelId, setSelectedModelId] =
    useState("");

  const [rowIndex, setRowIndex] =
    useState(0);

  const [shapLoading, setShapLoading] =
    useState(false);

  const [shapError, setShapError] =
    useState("");

  const [shapResult, setShapResult] =
    useState<SHAPResponse | null>(null);


  // ============================================================
  // WHAT-IF SIMULATOR STATE
  // ============================================================

  const [whatIfValues, setWhatIfValues] =
    useState<Record<string, string>>({});

  const [baselineValues, setBaselineValues] =
    useState<Record<string, string>>({});

  const [simulationLoading, setSimulationLoading] =
    useState(false);

  const [simulationError, setSimulationError] =
    useState("");

  const [simulationResult, setSimulationResult] =
    useState<PredictionResponse | null>(null);

  const [baselinePrediction, setBaselinePrediction] =
    useState<PredictionResponse | null>(null);

  const [simulationExplanation, setSimulationExplanation] =
    useState<WhatIfExplanation | null>(null);

  // ============================================================
  // LOAD DATASET ID
  // ============================================================

  useEffect(() => {
    const params = new URLSearchParams(
      window.location.search
    );

    const id = Number(
      params.get("id")
    );

    if (
      !id ||
      Number.isNaN(id)
    ) {
      setError(
        "No valid dataset ID was provided."
      );

      setLoading(false);
      return;
    }

    setDatasetId(id);
  }, []);

  // ============================================================
  // LOAD ML INFO
  // ============================================================

  useEffect(() => {
    if (!datasetId) {
      return;
    }

    async function loadInfo() {
      try {
        setLoading(true);
        setError("");

        const response =
          await fetch(
            `${API_BASE}/datasets/${datasetId}/ml/info`,
            { headers: getAuthHeaders() }
          );

        if (!response.ok) {
          throw new Error(
            "Unable to load ML dataset information."
          );
        }

        const data: MLInfo =
          await response.json();

        setInfo(data);

        const preferredTarget =
          data.target_candidates.find(
            (candidate) =>
              candidate.name.toLowerCase() ===
              "profit"
          ) ||
          data.target_candidates.find(
            (candidate) =>
              candidate.name.toLowerCase() ===
              "target"
          ) ||
          data.target_candidates.find(
            (candidate) =>
              candidate.name.toLowerCase() ===
              "sales"
          ) ||
          data.target_candidates.find(
            (candidate) =>
              (
                candidate.type ||
                candidate.suggested_problem_type ||
                ""
              )
                .toLowerCase()
                .includes("numeric")
          ) ||
          data.target_candidates[0];

        if (preferredTarget) {
          setTargetColumn(
            preferredTarget.name
          );
        } else if (
          data.numeric_columns.length > 0
        ) {
          setTargetColumn(
            data.numeric_columns[0]
          );
        }
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Something went wrong while loading the dataset."
        );
      } finally {
        setLoading(false);
      }
    }

    loadInfo();
  }, [datasetId]);

  // ============================================================
  // TRAIN MODELS
  // ============================================================

  async function trainModels() {
    if (
      !datasetId ||
      !targetColumn
    ) {
      return;
    }

    try {
      setTraining(true);
      setError("");

      setResult(null);

      setShapResult(null);
      setShapError("");
      setSelectedModelId("");
      setRowIndex(0);
      setWhatIfValues({});
      setBaselineValues({});
      setSimulationResult(null);
      setBaselinePrediction(null);
      setSimulationExplanation(null);
      setSimulationError("");

      const response =
        await fetch(
          `${API_BASE}/datasets/${datasetId}/ml/train`,
          {
            method: "POST",
            headers: {
              ...getAuthHeaders(),
              "Content-Type":
                "application/json",
            },
            body: JSON.stringify({
              target_column:
                targetColumn,
              test_size:
                testSize,
            }),
          }
        );

      const data =
        await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail ||
            "Model training failed."
        );
      }

      setResult(data);

      if (
        data.best_model?.model_id
      ) {
        setSelectedModelId(
          data.best_model.model_id
        );
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Model training failed. Please try again."
      );
    } finally {
      setTraining(false);
    }
  }

  // ============================================================
  // RUN SHAP
  // ============================================================

  async function explainPrediction() {
    if (
      !datasetId ||
      !selectedModelId
    ) {
      return;
    }

    try {
      setShapLoading(true);
      setShapError("");

      const params =
        new URLSearchParams({
          model_id:
            selectedModelId,
          row_index:
            String(rowIndex),
          top_n: "10",
        });

      const response =
        await fetch(
          `${API_BASE}/datasets/${datasetId}/ml/shap?${params.toString()}`,
          { headers: getAuthHeaders() }
        );

      const data =
        await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail ||
            "Unable to generate SHAP explanation."
        );
      }

      setShapResult(data);
    } catch (err) {
      setShapResult(null);

      setShapError(
        err instanceof Error
          ? err.message
          : "Unable to generate SHAP explanation."
      );
    } finally {
      setShapLoading(false);
    }
  }

  // ============================================================
  // WHAT-IF FEATURE SAFETY
  // ============================================================

  function getSimulatorFeatures() {
    if (!result?.feature_audit) {
      return [];
    }

    const audit = result.feature_audit;
    const excluded = new Set(
      audit.excluded_features.map((feature) =>
        feature.toLowerCase()
      )
    );
    const identifiers = new Set(
      audit.identifier_columns.map((feature) =>
        feature.toLowerCase()
      )
    );
    const leakage = new Set(
      audit.potential_leakage_columns.map((feature) =>
        feature.toLowerCase()
      )
    );

    const target = audit.target_column.toLowerCase();

    return audit.usable_features.filter((feature) => {
      const normalized = feature.toLowerCase();

      // Never expose the prediction target itself.
      if (normalized === target) {
        return false;
      }

      // Never expose columns the training audit explicitly excluded.
      if (excluded.has(normalized)) {
        return false;
      }

      // Identifier columns are not meaningful scenario controls.
      if (identifiers.has(normalized)) {
        return false;
      }

      // Potential target leakage must not be user-controlled in What-If.
      if (leakage.has(normalized)) {
        return false;
      }

      // Defensive rule for target-derived fields such as Profit_Margin
      // when predicting Profit, even if an older backend audit marked it usable.
      if (
        normalized === `${target}_margin` ||
        normalized === `profit_margin` && target === "profit"
      ) {
        return false;
      }

      return true;
    });
  }

  // ============================================================
  // INITIALIZE WHAT-IF SCENARIO
  // ============================================================

  useEffect(() => {
    if (!result?.feature_audit || !info) {
      return;
    }

    const usableFeatures = getSimulatorFeatures();

    const defaults: Record<string, string> = {};

    for (const feature of usableFeatures) {
      const columnInfo =
        info.columns_info.find(
          (column) =>
            column.name === feature
        );

      const type =
        result.feature_audit.date_columns.includes(
          feature
        )
          ? "date"
          : columnInfo?.type ||
            (info.numeric_columns.includes(
              feature
            )
              ? "numeric"
              : "categorical");

      defaults[feature] =
        exampleValueForFeature(
          feature,
          type
        );
    }

    setBaselineValues(defaults);
    setWhatIfValues(defaults);
    setSimulationResult(null);
    setBaselinePrediction(null);
    setSimulationExplanation(null);
    setSimulationError("");
  }, [result, info]);

  function getSimulatorFeatureType(
    feature: string
  ) {
    if (
      result?.feature_audit.date_columns.includes(
        feature
      )
    ) {
      return "date";
    }

    if (
      info?.numeric_columns.includes(
        feature
      )
    ) {
      return "numeric";
    }

    const columnInfo =
      info?.columns_info.find(
        (column) =>
          column.name === feature
      );

    return (
      columnInfo?.type ||
      "categorical"
    );
  }

  function convertSimulatorValues(
    values: Record<string, string>
  ): Record<string, unknown> {
    const converted: Record<
      string,
      unknown
    > = {};

    for (const [feature, value] of Object.entries(
      values
    )) {
      const type =
        getSimulatorFeatureType(
          feature
        );

      if (
        value === undefined ||
        value === null ||
        value === ""
      ) {
        converted[feature] = null;
        continue;
      }

      if (type === "numeric") {
        const numericValue = Number(value);

        converted[feature] = Number.isNaN(
          numericValue
        )
          ? null
          : numericValue;
      } else {
        converted[feature] = value;
      }
    }

    return converted;
  }

  async function runPrediction(
    values: Record<string, string>
  ): Promise<PredictionResponse> {
    if (!datasetId || !selectedModelId) {
      throw new Error(
        "Please select a trained model first."
      );
    }

    const response =
      await fetch(
        `${API_BASE}/datasets/${datasetId}/ml/predict`,
        {
          method: "POST",
          headers: {
            ...getAuthHeaders(),
            "Content-Type":
              "application/json",
          },
          body: JSON.stringify({
            model_id:
              selectedModelId,
            features:
              convertSimulatorValues(
                values
              ),
          }),
        }
      );

    const data =
      await response.json();

    if (!response.ok) {
      throw new Error(
        data.detail?.message ||
          data.detail ||
          "Prediction failed."
      );
    }

    return data as PredictionResponse;
  }

  async function runScenarioExplanation(
    values: Record<string, string>
  ): Promise<WhatIfExplanationResponse> {
    if (!datasetId || !selectedModelId) {
      throw new Error(
        "Please select a trained model first."
      );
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
          model_id: selectedModelId,
          features: convertSimulatorValues(values),
        }),
      }
    );

    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        data.detail?.message ||
          data.detail ||
          "Unable to explain the what-if prediction."
      );
    }

    return data as WhatIfExplanationResponse;
  }

  async function runWhatIfSimulation() {
    if (
      !datasetId ||
      !selectedModelId ||
      !result
    ) {
      return;
    }

    try {
      setSimulationLoading(true);
      setSimulationError("");

      const [baseline, scenarioExplanation] =
        await Promise.all([
          runPrediction(
            baselineValues
          ),
          runScenarioExplanation(
            whatIfValues
          ),
        ]);

      const scenario: PredictionResponse = {
        dataset_id:
          scenarioExplanation.dataset_id,
        dataset_name:
          scenarioExplanation.dataset_name,
        status:
          scenarioExplanation.status,
        model_id:
          scenarioExplanation.model_id,
        model_name:
          scenarioExplanation.model_name,
        prediction:
          scenarioExplanation.prediction,
        probabilities: null,
        classes: null,
        features_used:
          scenarioExplanation.features_used,
        model_features_used:
          scenarioExplanation.model_features_used,
        expected_model_columns:
          scenarioExplanation.expected_model_columns,
      };

      setBaselinePrediction(
        baseline
      );
      setSimulationResult(
        scenario
      );
      setSimulationExplanation(
        scenarioExplanation.explanation
      );
    } catch (err) {
      setSimulationResult(null);
      setBaselinePrediction(null);
      setSimulationExplanation(null);

      setSimulationError(
        err instanceof Error
          ? err.message
          : "Unable to run the what-if simulation."
      );
    } finally {
      setSimulationLoading(false);
    }
  }

  function resetWhatIfScenario() {
    setWhatIfValues({
      ...baselineValues,
    });
    setSimulationResult(null);
    setSimulationExplanation(null);
    setSimulationError("");
  }

  // ============================================================
  // FEATURE AUDIT
  // ============================================================

  const audit =
    result?.feature_audit;

  const featureCounts =
    useMemo(() => {
      if (!audit) {
        return {
          usable: 0,
          excluded: 0,
          warnings: 0,
        };
      }

      return {
        usable:
          audit.usable_features.length,
        excluded:
          audit.excluded_features.length,
        warnings:
          audit.potential_leakage_columns
            .length,
      };
    }, [audit]);

  // ============================================================
  // FEATURE IMPORTANCE
  // ============================================================

  const sortedImportance =
    useMemo(() => {
      if (!result?.models) {
        return [];
      }

      const model =
        result.best_model;

      return [
        ...(model.feature_importance ||
          []),
      ]
        .sort(
          (a, b) =>
            b.importance -
            a.importance
        )
        .slice(0, 10);
    }, [result]);

  // ============================================================
  // SHAP BAR SCALE
  // ============================================================

  const maxShapImpact =
    useMemo(() => {
      if (
        !shapResult?.top_features?.length
      ) {
        return 1;
      }

      return Math.max(
        ...shapResult.top_features.map(
          (item) => item.impact
        ),
        1
      );
    }, [shapResult]);

  // ============================================================
  // LOADING STATE
  // ============================================================

  if (loading) {
    return (
      <main
        className={
          styles.loadingPage
        }
      >
        <div
          className={
            styles.loadingOrb
          }
        >
          <BrainCircuit
            size={30}
          />
        </div>

        <p>
          Loading Model Lab...
        </p>

        <span>
          Preparing your dataset
          for machine learning.
        </span>
      </main>
    );
  }

  // ============================================================
  // ERROR STATE
  // ============================================================

  if (!info) {
    return (
      <main
        className={
          styles.errorPage
        }
      >
        <div
          className={
            styles.errorCard
          }
        >
          <TriangleAlert
            size={28}
          />

          <h1>
            Unable to open
            Model Lab
          </h1>

          <p>
            {error ||
              "Dataset information could not be loaded."}
          </p>

          <button
            className={
              styles.secondaryButton
            }
            onClick={() =>
              router.push(
                "/workspace"
              )
            }
          >
            <ArrowLeft
              size={17}
            />

            Back to workspace
          </button>
        </div>
      </main>
    );
  }

  // ============================================================
  // MAIN UI
  // ============================================================

  return (
    <main
      className={styles.page}
    >
      <div
        className={
          styles.backgroundGlowOne
        }
      />

      <div
        className={
          styles.backgroundGlowTwo
        }
      />

      <div
        className={styles.shell}
      >
        {/* =====================================================
            TOP BAR
        ====================================================== */}

        <header
          className={
            styles.topbar
          }
        >
          <button
            className={
              styles.backButton
            }
            onClick={() =>
              router.push(
                `/workspace?id=${info.dataset_id}`
              )
            }
          >
            <ArrowLeft
              size={17}
            />

            Workspace
          </button>

          <div
            className={
              styles.productMark
            }
          >
            <div
              className={
                styles.markIcon
              }
            >
              <BrainCircuit
                size={18}
              />
            </div>

            <span>
              AegisAI
            </span>

            <span
              className={
                styles.markDivider
              }
            >
              /
            </span>

            <span
              className={
                styles.markSection
              }
            >
              Model Lab
            </span>
          </div>

          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: "16px",
            }}
          >
            <button
              type="button"
              onClick={() =>
                router.push(
                  `/workspace/decision?id=${info.dataset_id}`
                )
              }
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                gap: "8px",
                padding: "11px 16px",
                border: "1px solid rgba(23, 59, 50, 0.14)",
                borderRadius: "10px",
                background: "#173b32",
                color: "#f8f6f0",
                fontSize: "12px",
                fontWeight: 800,
                cursor: "pointer",
                whiteSpace: "nowrap",
              }}
            >
              Open Decision Center
              <ArrowUpRight size={16} />
            </button>

            <div
              className={
                styles.topStatus
              }
            >
              <span
                className={
                  styles.statusDot
                }
              />

              ML Engine Ready
            </div>
          </div>
        </header>

        {/* =====================================================
            HERO
        ====================================================== */}

        <section
          className={styles.hero}
        >
          <div
            className={
              styles.heroCopy
            }
          >
            <div
              className={
                styles.eyebrow
              }
            >
              <Sparkles
                size={15}
              />

              Intelligent Machine
              Learning
            </div>

            <h1>
              Train models.
              <br />

              <span>
                Understand why.
              </span>
            </h1>

            <p>
              AegisAI audits your
              features, prepares the
              dataset, trains multiple
              models, and turns their
              performance into
              interpretable intelligence.
            </p>
          </div>

          <div
            className={
              styles.heroMeta
            }
          >
            <div
              className={
                styles.datasetBadge
              }
            >
              <Database
                size={16}
              />

              <div>
                <strong>
                  {info.dataset_name}
                </strong>

                <span>
                  Dataset #
                  {info.dataset_id}
                  {" · "}
                  {info.rows.toLocaleString()}
                  {" rows"}
                </span>
              </div>
            </div>
          </div>
        </section>

        {/* =====================================================
            ERROR BANNER
        ====================================================== */}

        {error && (
          <div
            className={
              styles.errorBanner
            }
          >
            <TriangleAlert
              size={18}
            />

            <span>
              {error}
            </span>
          </div>
        )}

        {/* =====================================================
            CONFIGURE
        ====================================================== */}

        <section
          className={
            styles.controlPanel
          }
        >
          <div
            className={
              styles.panelHeading
            }
          >
            <div>
              <span
                className={
                  styles.panelEyebrow
                }
              >
                01 / CONFIGURE
              </span>

              <h2>
                Define your
                prediction task
              </h2>
            </div>

            <div
              className={
                styles.problemPill
              }
            >
              <Target
                size={15}
              />

              Auto-detected
            </div>
          </div>

          <div
            className={
              styles.controls
            }
          >
            <div
              className={
                styles.controlGroup
              }
            >
              <label htmlFor="target">
                Target column
              </label>

              <div
                className={
                  styles.selectWrap
                }
              >
                <select
                  id="target"
                  value={
                    targetColumn
                  }
                  onChange={(event) =>
                    setTargetColumn(
                      event.target.value
                    )
                  }
                  disabled={
                    training
                  }
                >
                  {info.target_candidates.map(
                    (candidate) => (
                      <option
                        key={
                          candidate.name
                        }
                        value={
                          candidate.name
                        }
                      >
                        {candidate.name}
                      </option>
                    )
                  )}

                  {!info.target_candidates.some(
                    (candidate) =>
                      candidate.name ===
                      targetColumn
                  ) &&
                    targetColumn && (
                      <option
                        value={
                          targetColumn
                        }
                      >
                        {targetColumn}
                      </option>
                    )}
                </select>

                <ChevronDown
                  size={17}
                />
              </div>
            </div>

            <div
              className={
                styles.controlGroup
              }
            >
              <label htmlFor="test-size">
                Test split
              </label>

              <div
                className={
                  styles.selectWrap
                }
              >
                <select
                  id="test-size"
                  value={
                    testSize
                  }
                  onChange={(event) =>
                    setTestSize(
                      Number(
                        event.target.value
                      )
                    )
                  }
                  disabled={
                    training
                  }
                >
                  <option value={0.15}>
                    15% test
                  </option>

                  <option value={0.2}>
                    20% test
                  </option>

                  <option value={0.25}>
                    25% test
                  </option>

                  <option value={0.3}>
                    30% test
                  </option>
                </select>

                <ChevronDown
                  size={17}
                />
              </div>
            </div>

            <button
              className={
                styles.trainButton
              }
              onClick={
                trainModels
              }
              disabled={
                !targetColumn ||
                training
              }
            >
              {training ? (
                <>
                  <Loader2
                    size={18}
                    className={
                      styles.spin
                    }
                  />

                  Training
                  models...
                </>
              ) : (
                <>
                  <Play
                    size={17}
                    fill="currentColor"
                  />

                  Train models
                </>
              )}
            </button>
          </div>
        </section>

        {/* =====================================================
            FEATURE AUDIT
        ====================================================== */}

        {audit && (
          <section
            className={
              styles.auditSection
            }
          >
            <div
              className={
                styles.sectionHeader
              }
            >
              <div>
                <span
                  className={
                    styles.sectionEyebrow
                  }
                >
                  02 / FEATURE AUDIT
                </span>

                <h2>
                  Know what enters
                  the model
                </h2>
              </div>

              <span
                className={
                  styles.auditTarget
                }
              >
                Target ·{" "}
                <strong>
                  {audit.target_column}
                </strong>
              </span>
            </div>

            <div
              className={
                styles.auditGrid
              }
            >
              <div
                className={
                  styles.auditCard
                }
              >
                <div
                  className={`${styles.auditIcon} ${styles.good}`}
                >
                  <CheckCircle2
                    size={18}
                  />
                </div>

                <div>
                  <span>
                    Usable features
                  </span>

                  <strong>
                    {featureCounts.usable}
                  </strong>
                </div>

                <small>
                  Ready for training
                </small>
              </div>

              <div
                className={
                  styles.auditCard
                }
              >
                <div
                  className={`${styles.auditIcon} ${styles.neutral}`}
                >
                  <ShieldAlert
                    size={18}
                  />
                </div>

                <div>
                  <span>
                    Excluded
                  </span>

                  <strong>
                    {
                      featureCounts.excluded
                    }
                  </strong>
                </div>

                <small>
                  Identifier / unsafe
                  features
                </small>
              </div>

              <div
                className={
                  styles.auditCard
                }
              >
                <div
                  className={`${styles.auditIcon} ${styles.warning}`}
                >
                  <TriangleAlert
                    size={18}
                  />
                </div>

                <div>
                  <span>
                    Warnings
                  </span>

                  <strong>
                    {
                      featureCounts.warnings
                    }
                  </strong>
                </div>

                <small>
                  Possible target
                  leakage
                </small>
              </div>

              <div
                className={
                  styles.auditCard
                }
              >
                <div
                  className={`${styles.auditIcon} ${styles.blue}`}
                >
                  <TrendingUp
                    size={18}
                  />
                </div>

                <div>
                  <span>
                    Dataset size
                  </span>

                  <strong>
                    {
                      result?.rows_used ??
                      info.rows
                    }
                  </strong>
                </div>

                <small>
                  Rows used for
                  training
                </small>
              </div>
            </div>

            <div
              className={
                styles.auditDetails
              }
            >
              <div
                className={
                  styles.detailColumn
                }
              >
                <div
                  className={
                    styles.detailTitle
                  }
                >
                  <span
                    className={
                      styles.detailDot
                    }
                  />

                  Excluded features
                </div>

                {audit.excluded_features
                  .length > 0 ? (
                  <div
                    className={
                      styles.chips
                    }
                  >
                    {audit.excluded_features.map(
                      (feature) => (
                        <span
                          key={feature}
                          className={
                            styles.excludedChip
                          }
                        >
                          {feature}
                        </span>
                      )
                    )}
                  </div>
                ) : (
                  <span
                    className={
                      styles.emptyText
                    }
                  >
                    None detected
                  </span>
                )}
              </div>

              <div
                className={
                  styles.detailColumn
                }
              >
                <div
                  className={
                    styles.detailTitle
                  }
                >
                  <span
                    className={`${styles.detailDot} ${styles.warningDot}`}
                  />

                  Leakage warnings
                </div>

                {audit
                  .potential_leakage_columns
                  .length > 0 ? (
                  <div
                    className={
                      styles.chips
                    }
                  >
                    {audit.potential_leakage_columns.map(
                      (feature) => (
                        <span
                          key={feature}
                          className={
                            styles.warningChip
                          }
                        >
                          <TriangleAlert
                            size={13}
                          />

                          {feature}
                        </span>
                      )
                    )}
                  </div>
                ) : (
                  <span
                    className={
                      styles.emptyText
                    }
                  >
                    No potential
                    target leakage
                    detected
                  </span>
                )}
              </div>
            </div>

            {audit.date_columns
              .length > 0 && (
              <div
                className={
                  styles.infoStrip
                }
              >
                <Database
                  size={16}
                />

                <span>
                  Date-aware
                  preprocessing
                  detected{" "}
                  <strong>
                    {audit.date_columns.join(
                      ", "
                    )}
                  </strong>{" "}
                  and converted it
                  into calendar
                  features before
                  training.
                </span>
              </div>
            )}
          </section>
        )}

        {/* =====================================================
            RESULTS
        ====================================================== */}

        {result && (
          <>
            <section
              className={
                styles.resultsSection
              }
            >
              <div
                className={
                  styles.sectionHeader
                }
              >
                <div>
                  <span
                    className={
                      styles.sectionEyebrow
                    }
                  >
                    03 / RESULTS
                  </span>

                  <h2>
                    Model performance
                  </h2>
                </div>

                <div
                  className={
                    styles.resultMeta
                  }
                >
                  <span>
                    {result.problem_type ===
                    "classification"
                      ? "Classification"
                      : "Regression"}
                  </span>

                  <span>·</span>

                  <span>
                    {
                      result.training_rows
                    }{" "}
                    train /{" "}
                    {
                      result.testing_rows
                    }{" "}
                    test
                  </span>
                </div>
              </div>

              <div
                className={
                  styles.modelGrid
                }
              >
                {result.models.map(
                  (model, modelIndex) => {
                    const isBest =
                      model.model_id ===
                      result
                        .best_model
                        .model_id;

                    const isSelected =
                      model.model_id ===
                      selectedModelId;

                    const score =
                      metricValue(
                        model,
                        result.problem_type
                      );

                    const bestScore =
                      metricValue(
                        result.best_model,
                        result.problem_type
                      );

                    const relativeScore =
                      score !== undefined &&
                      score !== null &&
                      bestScore !== undefined &&
                      bestScore !== null &&
                      bestScore !== 0
                        ? Math.max(
                            0,
                            Math.min(
                              100,
                              Math.abs(
                                score /
                                  bestScore
                              ) * 100
                            )
                          )
                        : 0;

                    return (
                      <article
                        key={
                          model.model_id
                        }
                        className={`${styles.modelCard} ${
                          isBest
                            ? styles.bestModel
                            : ""
                        }`}
                      >
                        <div
                          style={{
                            position:
                              "absolute",
                            top: "18px",
                            left: "18px",
                            width: "30px",
                            height: "30px",
                            display: "grid",
                            placeItems:
                              "center",
                            borderRadius:
                              "50%",
                            background:
                              isBest
                                ? "#173b32"
                                : "rgba(17, 23, 19, 0.07)",
                            color: isBest
                              ? "#c8ff42"
                              : "#173b32",
                            fontSize: "11px",
                            fontWeight: 800,
                          }}
                        >
                          #{modelIndex + 1}
                        </div>

                        {isBest && (
                          <div
                            className={
                              styles.bestBadge
                            }
                          >
                            <Sparkles
                              size={13}
                            />

                            Best test
                            performance
                          </div>
                        )}

                        <div
                          className={
                            styles.modelHeader
                          }
                          style={{
                            paddingLeft:
                              "42px",
                          }}
                        >
                          <div>
                            <span
                              className={
                                styles.modelType
                              }
                            >
                              {
                                result.problem_type
                              }
                            </span>

                            <h3>
                              {
                                model.model_name
                              }
                            </h3>
                          </div>

                          <div
                            className={
                              styles.modelScore
                            }
                          >
                            <span>
                              {metricLabel(
                                result.problem_type
                              )}
                            </span>

                            <strong>
                              {formatNumber(
                                metricValue(
                                  model,
                                  result.problem_type
                                ),
                                4
                              )}
                            </strong>
                          </div>
                        </div>

                        <div
                          style={{
                            margin:
                              "0 0 18px",
                            height: "5px",
                            overflow:
                              "hidden",
                            borderRadius:
                              "999px",
                            background:
                              "rgba(17, 23, 19, 0.08)",
                          }}
                        >
                          <div
                            style={{
                              width: `${relativeScore}%`,
                              height: "100%",
                              borderRadius:
                                "inherit",
                              background:
                                isBest
                                  ? "#173b32"
                                  : "#8fa68f",
                              transition:
                                "width 300ms ease",
                            }}
                          />
                        </div>

                        <div
                          className={
                            styles.metrics
                          }
                        >
                          {result.problem_type ===
                          "classification" ? (
                            <>
                              <div>
                                <span>
                                  Accuracy
                                </span>

                                <strong>
                                  {formatNumber(
                                    model
                                      .metrics
                                      .accuracy,
                                    4
                                  )}
                                </strong>
                              </div>

                              <div>
                                <span>
                                  F1 Score
                                </span>

                                <strong>
                                  {formatNumber(
                                    model
                                      .metrics
                                      .f1_score,
                                    4
                                  )}
                                </strong>
                              </div>

                              <div>
                                <span>
                                  ROC-AUC
                                </span>

                                <strong>
                                  {formatNumber(
                                    model
                                      .metrics
                                      .roc_auc,
                                    4
                                  )}
                                </strong>
                              </div>
                            </>
                          ) : (
                            <>
                              <div>
                                <span>
                                  MAE
                                </span>

                                <strong>
                                  {formatNumber(
                                    model
                                      .metrics
                                      .mae,
                                    2
                                  )}
                                </strong>
                              </div>

                              <div>
                                <span>
                                  RMSE
                                </span>

                                <strong>
                                  {formatNumber(
                                    model
                                      .metrics
                                      .rmse,
                                    2
                                  )}
                                </strong>
                              </div>

                              <div>
                                <span>
                                  R²
                                </span>

                                <strong>
                                  {formatNumber(
                                    model
                                      .metrics
                                      .r2_score,
                                    4
                                  )}
                                </strong>
                              </div>
                            </>
                          )}
                        </div>

                        <button
                          type="button"
                          onClick={() => {
                            setSelectedModelId(
                              model.model_id
                            );
                            setShapResult(null);
                            setShapError("");
                            setSimulationResult(null);
                            setBaselinePrediction(null);
                            setSimulationExplanation(null);
                            setSimulationError("");
                          }}
                          style={{
                            width: "100%",
                            marginTop: "18px",
                            minHeight: "42px",
                            border: isSelected
                              ? "1px solid #173b32"
                              : "1px solid rgba(17, 23, 19, 0.12)",
                            borderRadius: "10px",
                            background: isSelected
                              ? "#173b32"
                              : "rgba(255,255,255,0.62)",
                            color: isSelected
                              ? "#c8ff42"
                              : "#173b32",
                            fontSize: "11px",
                            fontWeight: 800,
                            letterSpacing: "0.04em",
                            cursor: "pointer",
                          }}
                        >
                          {isSelected ? (
                            <>
                              <CheckCircle2
                                size={14}
                                style={{
                                  verticalAlign:
                                    "middle",
                                  marginRight: "6px",
                                }}
                              />
                              Selected for Explainability
                            </>
                          ) : (
                            "Use this model"
                          )}
                        </button>
                      </article>
                    );
                  }
                )}
              </div>
            </section>

            {/* =================================================
                WHAT-IF PREDICTION SIMULATOR
            ================================================== */}

            <section
              style={{
                marginTop: "28px",
                padding: "30px",
                borderRadius: "28px",
                background:
                  "rgba(248, 246, 240, 0.82)",
                border:
                  "1px solid rgba(17, 23, 19, 0.09)",
                boxShadow:
                  "0 20px 60px rgba(17, 23, 19, 0.06)",
              }}
            >
              <div
                className={styles.sectionHeader}
              >
                <div>
                  <span
                    className={
                      styles.sectionEyebrow
                    }
                  >
                    05 / WHAT-IF SIMULATOR
                  </span>

                  <h2>
                    Change the inputs.
                    See the prediction.
                  </h2>
                </div>

                <span
                  className={
                    styles.modelReference
                  }
                >
                  {result.best_model.model_name}
                </span>
              </div>

              <div
                style={{
                  display: "grid",
                  gridTemplateColumns:
                    "minmax(0, 1fr) minmax(260px, 0.72fr)",
                  gap: "24px",
                  alignItems: "start",
                }}
              >
                <div
                  style={{
                    padding: "22px",
                    borderRadius: "22px",
                    background:
                      "rgba(255, 255, 255, 0.54)",
                    border:
                      "1px solid rgba(17, 23, 19, 0.07)",
                  }}
                >
                  <div
                    style={{
                      display: "flex",
                      justifyContent:
                        "space-between",
                      alignItems: "center",
                      gap: "12px",
                      marginBottom: "18px",
                    }}
                  >
                    <div>
                      <strong
                        style={{
                          display: "block",
                          fontSize: "15px",
                          marginBottom: "4px",
                        }}
                      >
                        Scenario controls
                      </strong>

                      <span
                        style={{
                          fontSize: "12px",
                          opacity: 0.62,
                        }}
                      >
                        Edit the values you want
                        AegisAI to simulate.
                      </span>
                    </div>

                    <button
                      type="button"
                      onClick={
                        resetWhatIfScenario
                      }
                      style={{
                        border: "1px solid rgba(17, 23, 19, 0.12)",
                        background: "transparent",
                        borderRadius: "999px",
                        padding: "8px 12px",
                        fontSize: "12px",
                        fontWeight: 700,
                        cursor: "pointer",
                      }}
                    >
                      Reset
                    </button>
                  </div>

                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns:
                        "repeat(2, minmax(0, 1fr))",
                      gap: "14px",
                    }}
                  >
                    {getSimulatorFeatures().map((feature) => {
                        const type =
                          getSimulatorFeatureType(
                            feature
                          );

                        return (
                          <div
                            key={feature}
                            style={{
                              minWidth: 0,
                            }}
                          >
                            <label
                              htmlFor={`what-if-${feature}`}
                              style={{
                                display: "block",
                                fontSize: "11px",
                                fontWeight: 800,
                                letterSpacing:
                                  "0.04em",
                                textTransform:
                                  "uppercase",
                                marginBottom: "7px",
                                opacity: 0.68,
                              }}
                            >
                              {formatFeatureName(
                                feature
                              )}
                            </label>

                            <input
                              id={`what-if-${feature}`}
                              type={
                                type ===
                                "numeric"
                                  ? "number"
                                  : type ===
                                    "date"
                                  ? "date"
                                  : "text"
                              }
                              step={
                                type ===
                                "numeric"
                                  ? "any"
                                  : undefined
                              }
                              value={
                                whatIfValues[
                                  feature
                                ] ?? ""
                              }
                              onChange={(
                                event
                              ) => {
                                setWhatIfValues(
                                  (current) => ({
                                    ...current,
                                    [feature]:
                                      event.target
                                        .value,
                                  })
                                );

                                setSimulationResult(
                                  null
                                );
                                setSimulationExplanation(
                                  null
                                );
                                setSimulationError(
                                  ""
                                );
                              }}
                              style={{
                                width: "100%",
                                boxSizing:
                                  "border-box",
                                border:
                                  "1px solid rgba(17, 23, 19, 0.12)",
                                background:
                                  "rgba(255, 255, 255, 0.78)",
                                borderRadius: "12px",
                                padding:
                                  "11px 12px",
                                fontSize: "13px",
                                color:
                                  "#111713",
                                outline: "none",
                              }}
                            />
                          </div>
                        );
                      })}
                  </div>

                  <div
                    style={{
                      marginTop: "16px",
                      padding: "12px 14px",
                      borderRadius: "12px",
                      background: "rgba(23, 59, 50, 0.045)",
                      border: "1px solid rgba(23, 59, 50, 0.08)",
                      fontSize: "11px",
                      lineHeight: 1.55,
                      color: "rgba(17, 23, 19, 0.68)",
                    }}
                  >
                    <strong style={{ color: "#173B32" }}>Grounded simulation.</strong>{" "}
                    The controls above are limited to features accepted by the
                    model audit. Target, identifier, and potential leakage
                    columns are excluded from the scenario.
                  </div>

                  <button
                    type="button"
                    onClick={
                      runWhatIfSimulation
                    }
                    disabled={
                      simulationLoading ||
                      !selectedModelId
                    }
                    style={{
                      width: "100%",
                      marginTop: "20px",
                      border: "none",
                      borderRadius: "14px",
                      padding: "14px 18px",
                      background: "#173B32",
                      color: "#F8F6F0",
                      fontSize: "13px",
                      fontWeight: 800,
                      cursor:
                        simulationLoading
                          ? "wait"
                          : "pointer",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      gap: "9px",
                      opacity:
                        simulationLoading ||
                        !selectedModelId
                          ? 0.6
                          : 1,
                    }}
                  >
                    {simulationLoading ? (
                      <>
                        <Loader2
                          size={16}
                          className={
                            styles.spin
                          }
                        />
                        Running simulation...
                      </>
                    ) : (
                      <>
                        <Play
                          size={16}
                          fill="currentColor"
                        />
                        Run what-if simulation
                      </>
                    )}
                  </button>

                  {simulationError && (
                    <div
                      style={{
                        marginTop: "14px",
                        padding: "12px 14px",
                        borderRadius: "12px",
                        background:
                          "rgba(140, 91, 77, 0.08)",
                        border:
                          "1px solid rgba(140, 91, 77, 0.14)",
                        fontSize: "12px",
                        lineHeight: 1.5,
                      }}
                    >
                      <TriangleAlert
                        size={14}
                        style={{
                          verticalAlign:
                            "-2px",
                          marginRight: "6px",
                        }}
                      />
                      {simulationError}
                    </div>
                  )}
                </div>

                <div
                  style={{
                    display: "grid",
                    gap: "14px",
                  }}
                >
                  <div
                    style={{
                      padding: "22px",
                      borderRadius: "22px",
                      background:
                        "#173B32",
                      color: "#F8F6F0",
                      minHeight: "150px",
                      display: "flex",
                      flexDirection: "column",
                      justifyContent: "space-between",
                    }}
                  >
                    <span
                      style={{
                        fontSize: "11px",
                        fontWeight: 800,
                        letterSpacing:
                          "0.08em",
                        textTransform:
                          "uppercase",
                        opacity: 0.62,
                      }}
                    >
                      What-if prediction
                    </span>

                    <strong
                      style={{
                        fontSize: "clamp(30px, 4vw, 48px)",
                        lineHeight: 1,
                        letterSpacing:
                          "-0.05em",
                      }}
                    >
                      {formatPrediction(
                        simulationResult?.prediction
                      )}
                    </strong>

                    <span
                      style={{
                        fontSize: "12px",
                        opacity: 0.68,
                      }}
                    >
                      {simulationResult
                        ? `${simulationResult.model_name} · verified model output`
                        : "Run a scenario to generate a prediction"}
                    </span>
                  </div>

                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns:
                        "1fr 1fr",
                      gap: "14px",
                    }}
                  >
                    <div
                      style={{
                        padding: "18px",
                        borderRadius: "18px",
                        background:
                          "rgba(23, 59, 50, 0.055)",
                        border:
                          "1px solid rgba(23, 59, 50, 0.10)",
                      }}
                    >
                      <span
                        style={{
                          display: "block",
                          fontSize: "11px",
                          fontWeight: 800,
                          textTransform:
                            "uppercase",
                          letterSpacing:
                            "0.06em",
                          opacity: 0.58,
                          marginBottom: "8px",
                        }}
                      >
                        Reference scenario
                      </span>

                      <strong
                        style={{
                          fontSize: "23px",
                          letterSpacing:
                            "-0.03em",
                        }}
                      >
                        {formatPrediction(
                          baselinePrediction?.prediction
                        )}
                      </strong>
                    </div>

                    <div
                      style={{
                        padding: "18px",
                        borderRadius: "18px",
                        background:
                          "rgba(199, 243, 107, 0.22)",
                        border:
                          "1px solid rgba(23, 59, 50, 0.08)",
                      }}
                    >
                      <span
                        style={{
                          display: "block",
                          fontSize: "11px",
                          fontWeight: 800,
                          textTransform:
                            "uppercase",
                          letterSpacing:
                            "0.06em",
                          opacity: 0.58,
                          marginBottom: "8px",
                        }}
                      >
                        Change
                      </span>

                      <strong
                        style={{
                          fontSize: "23px",
                          letterSpacing:
                            "-0.03em",
                        }}
                      >
                        {typeof baselinePrediction
                          ?.prediction ===
                          "number" &&
                        typeof simulationResult
                          ?.prediction ===
                          "number"
                          ? `${
                              simulationResult.prediction -
                                baselinePrediction.prediction >=
                              0
                                ? "+"
                                : ""
                            }${formatNumber(
                              simulationResult.prediction -
                                baselinePrediction.prediction,
                              2
                            )}`
                          : "—"}
                      </strong>

                      <span
                        style={{
                          display: "block",
                          marginTop: "6px",
                          fontSize: "11px",
                          fontWeight: 700,
                          opacity: 0.62,
                        }}
                      >
                        {typeof baselinePrediction?.prediction === "number" &&
                        typeof simulationResult?.prediction === "number" &&
                        baselinePrediction.prediction !== 0
                          ? `${
                              simulationResult.prediction -
                                baselinePrediction.prediction >=
                              0
                                ? "+"
                                : ""
                            }${formatNumber(
                              ((simulationResult.prediction -
                                baselinePrediction.prediction) /
                                Math.abs(baselinePrediction.prediction)) *
                                100,
                              1
                            )}% vs reference`
                          : "Relative change unavailable"}
                      </span>
                    </div>
                  </div>

                  {simulationExplanation && (
                    <div
                      style={{
                        padding: "20px",
                        borderRadius: "18px",
                        background:
                          "rgba(248, 246, 240, 0.78)",
                        border:
                          "1px solid rgba(17, 23, 19, 0.08)",
                      }}
                    >
                      <div
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          alignItems: "center",
                          gap: "12px",
                          marginBottom: "16px",
                        }}
                      >
                        <div>
                          <strong
                            style={{
                              display: "block",
                              fontSize: "14px",
                              marginBottom: "4px",
                            }}
                          >
                            Why this prediction?
                          </strong>

                          <span
                            style={{
                              fontSize: "11px",
                              opacity: 0.62,
                            }}
                          >
                            SHAP explanation ·{" "}
                            {simulationExplanation.background_rows} reference rows
                          </span>
                        </div>

                        <span
                          style={{
                            fontSize: "11px",
                            fontWeight: 800,
                            padding: "6px 9px",
                            borderRadius: "999px",
                            background:
                              "rgba(199, 243, 107, 0.28)",
                          }}
                        >
                          {simulationExplanation.feature_count} features
                        </span>
                      </div>

                      <div
                        style={{
                          display: "grid",
                          gap: "10px",
                        }}
                      >
                        {simulationExplanation.top_features
                          .slice(0, 6)
                          .map((item, index) => {
                            const maxImpact =
                              Math.max(
                                ...simulationExplanation.top_features.map(
                                  (feature) =>
                                    feature.impact
                                ),
                                1
                              );

                            const width =
                              (item.impact /
                                maxImpact) *
                              100;

                            const positive =
                              item.direction ===
                              "positive";

                            return (
                              <div
                                key={`${item.feature}-${index}`}
                              >
                                <div
                                  style={{
                                    display: "flex",
                                    justifyContent:
                                      "space-between",
                                    gap: "12px",
                                    marginBottom: "5px",
                                  }}
                                >
                                  <span
                                    style={{
                                      fontSize: "12px",
                                      fontWeight: 700,
                                      overflow:
                                        "hidden",
                                      textOverflow:
                                        "ellipsis",
                                      whiteSpace:
                                        "nowrap",
                                    }}
                                    title={
                                      item.feature
                                    }
                                  >
                                    {formatFeatureName(
                                      item.feature
                                    )}
                                  </span>

                                  <span
                                    style={{
                                      flexShrink: 0,
                                      fontSize: "12px",
                                      fontWeight: 800,
                                      color:
                                        positive
                                          ? "#173B32"
                                          : "#8C5B4D",
                                    }}
                                  >
                                    {positive
                                      ? "+"
                                      : ""}
                                    {formatNumber(
                                      item.shap_value,
                                      1
                                    )}
                                  </span>
                                </div>

                                <div
                                  style={{
                                    height: "7px",
                                    borderRadius: "999px",
                                    background:
                                      "rgba(17, 23, 19, 0.07)",
                                    overflow:
                                      "hidden",
                                  }}
                                >
                                  <div
                                    style={{
                                      width: `${Math.max(
                                        width,
                                        2
                                      )}%`,
                                      height: "100%",
                                      borderRadius:
                                        "999px",
                                      background:
                                        positive
                                          ? "#173B32"
                                          : "#8C5B4D",
                                      transition:
                                        "width 400ms ease",
                                    }}
                                  />
                                </div>
                              </div>
                            );
                          })}
                      </div>

                      <div
                        style={{
                          marginTop: "14px",
                          paddingTop: "12px",
                          borderTop:
                            "1px solid rgba(17, 23, 19, 0.07)",
                          display: "flex",
                          justifyContent:
                            "space-between",
                          gap: "12px",
                          fontSize: "11px",
                          opacity: 0.66,
                        }}
                      >
                        <span>
                          Base value
                        </span>

                        <strong>
                          {formatNumber(
                            simulationExplanation.base_value,
                            2
                          )}
                        </strong>
                      </div>
                    </div>
                  )}

                  <div
                    style={{
                      padding: "18px",
                      borderRadius: "18px",
                      background:
                        "rgba(17, 23, 19, 0.035)",
                      border:
                        "1px solid rgba(17, 23, 19, 0.07)",
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: "8px",
                        marginBottom: "7px",
                      }}
                    >
                      <CheckCircle2
                        size={16}
                      />

                      <strong
                        style={{
                          fontSize: "13px",
                        }}
                      >
                        Grounded simulation
                      </strong>
                    </div>

                    <p
                      style={{
                        margin: 0,
                        fontSize: "12px",
                        lineHeight: 1.55,
                        opacity: 0.65,
                      }}
                    >
                      The value above comes directly
                      from the saved preprocessing
                      pipeline and trained model. No
                      LLM-generated number is used for
                      the prediction.
                    </p>
                  </div>
                </div>
              </div>
            </section>

            {/* =================================================
                FEATURE IMPORTANCE
            ================================================== */}

            <section
              className={
                styles.importanceSection
              }
            >
              <div
                className={
                  styles.sectionHeader
                }
              >
                <div>
                  <span
                    className={
                      styles.sectionEyebrow
                    }
                  >
                    04 / MODEL INTELLIGENCE
                  </span>

                  <h2>
                    What drives the
                    prediction?
                  </h2>
                </div>

                <span
                  className={
                    styles.modelReference
                  }
                >
                  {
                    result.best_model
                      .model_name
                  }
                </span>
              </div>

              {sortedImportance.length >
              0 ? (
                <div
                  className={
                    styles.importanceCard
                  }
                >
                  {sortedImportance.map(
                    (
                      item,
                      index
                    ) => {
                      const maxImportance =
                        sortedImportance[0]
                          ?.importance ||
                        1;

                      const width =
                        (item.importance /
                          maxImportance) *
                        100;

                      return (
                        <div
                          className={
                            styles.importanceRow
                          }
                          key={
                            item.feature
                          }
                        >
                          <div
                            className={
                              styles.importanceLabel
                            }
                          >
                            <span>
                              {String(
                                index + 1
                              ).padStart(
                                2,
                                "0"
                              )}
                            </span>

                            <strong>
                              {formatFeatureName(
                                item.feature
                              )}
                            </strong>
                          </div>

                          <div
                            className={
                              styles.importanceBarTrack
                            }
                          >
                            <div
                              className={
                                styles.importanceBar
                              }
                              style={{
                                width: `${Math.max(
                                  width,
                                  1.5
                                )}%`,
                              }}
                            />
                          </div>

                          <span
                            className={
                              styles.importanceValue
                            }
                          >
                            {formatNumber(
                              item.importance,
                              4
                            )}
                          </span>
                        </div>
                      );
                    }
                  )}
                </div>
              ) : (
                <div
                  className={
                    styles.noImportance
                  }
                >
                  <BrainCircuit
                    size={24}
                  />

                  <p>
                    This model does not
                    expose native feature
                    importance. SHAP
                    explainability provides
                    deeper interpretation
                    below.
                  </p>
                </div>
              )}
            </section>

            {/* =================================================
                SHAP EXPLAINABILITY
            ================================================== */}

            <section
              className={
                styles.importanceSection
              }
              style={{
                marginTop: "28px",
              }}
            >
              <div
                className={
                  styles.sectionHeader
                }
              >
                <div>
                  <span
                    className={
                      styles.sectionEyebrow
                    }
                  >
                    06 / SHAP EXPLAINABILITY
                  </span>

                  <h2>
                    Why did this model
                    make this prediction?
                  </h2>
                </div>

                <span
                  className={
                    styles.modelReference
                  }
                >
                  Local explanation
                </span>
              </div>

              <div
                style={{
                  display: "grid",
                  gridTemplateColumns:
                    "minmax(0, 1fr) auto",
                  gap: "18px",
                  alignItems: "end",
                  marginBottom: "22px",
                }}
              >
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns:
                      "minmax(0, 1fr) minmax(150px, 220px)",
                    gap: "14px",
                  }}
                >
                  <div
                    className={
                      styles.controlGroup
                    }
                  >
                    <label htmlFor="shap-model">
                      Model to explain
                    </label>

                    <div
                      className={
                        styles.selectWrap
                      }
                    >
                      <select
                        id="shap-model"
                        value={
                          selectedModelId
                        }
                        onChange={(
                          event
                        ) => {
                          setSelectedModelId(
                            event.target
                              .value
                          );

                          setShapResult(
                            null
                          );

                          setShapError(
                            ""
                          );
                        }}
                      >
                        {result.models.map(
                          (model) => (
                            <option
                              key={
                                model.model_id
                              }
                              value={
                                model.model_id
                              }
                            >
                              {
                                model.model_name
                              }
                            </option>
                          )
                        )}
                      </select>

                      <ChevronDown
                        size={17}
                      />
                    </div>
                  </div>

                  <div
                    className={
                      styles.controlGroup
                    }
                  >
                    <label htmlFor="shap-row">
                      Dataset row
                    </label>

                    <input
                      id="shap-row"
                      type="number"
                      min={0}
                      max={
                        Math.max(
                          info.rows - 1,
                          0
                        )
                      }
                      value={
                        rowIndex
                      }
                      onChange={(
                        event
                      ) => {
                        const next =
                          Number(
                            event.target
                              .value
                          );

                        setRowIndex(
                          Math.max(
                            0,
                            Math.min(
                              Math.max(
                                info.rows -
                                  1,
                                0
                              ),
                              Number.isFinite(
                                next
                              )
                                ? next
                                : 0
                            )
                          )
                        );

                        setShapResult(
                          null
                        );

                        setShapError(
                          ""
                        );
                      }}
                    />
                  </div>
                </div>

                <button
                  className={
                    styles.trainButton
                  }
                  onClick={
                    explainPrediction
                  }
                  disabled={
                    shapLoading ||
                    !selectedModelId
                  }
                >
                  {shapLoading ? (
                    <>
                      <Loader2
                        size={18}
                        className={
                          styles.spin
                        }
                      />

                      Explaining...
                    </>
                  ) : (
                    <>
                      <Sparkles
                        size={17}
                      />

                      Explain prediction
                    </>
                  )}
                </button>
              </div>

              {shapError && (
                <div
                  className={
                    styles.errorBanner
                  }
                  style={{
                    marginBottom:
                      "18px",
                  }}
                >
                  <TriangleAlert
                    size={18}
                  />

                  <span>
                    {shapError}
                  </span>
                </div>
              )}

              {!shapResult &&
                !shapLoading && (
                  <div
                    className={
                      styles.noImportance
                    }
                  >
                    <BrainCircuit
                      size={26}
                    />

                    <div>
                      <strong
                        style={{
                          display:
                            "block",
                          marginBottom:
                            "6px",
                        }}
                      >
                        Ready for a
                        local explanation
                      </strong>

                      <p
                        style={{
                          margin: 0,
                        }}
                      >
                        Select a trained
                        model and dataset
                        row. AegisAI will
                        calculate the SHAP
                        contribution of
                        each transformed
                        feature to that
                        prediction.
                      </p>
                    </div>
                  </div>
                )}

              {shapResult && (
                <>
                  {/* =========================================
                      SHAP SUMMARY CARDS
                  ========================================== */}

                  <div
                    className={
                      styles.auditGrid
                    }
                    style={{
                      marginBottom:
                        "22px",
                    }}
                  >
                    <div
                      className={
                        styles.auditCard
                      }
                    >
                      <div
                        className={`${styles.auditIcon} ${styles.blue}`}
                      >
                        <Target
                          size={18}
                        />
                      </div>

                      <div>
                        <span>
                          Prediction
                        </span>

                        <strong>
                          {formatPrediction(
                            shapResult.prediction
                          )}
                        </strong>
                      </div>

                      <small>
                        Row{" "}
                        {
                          shapResult.row_index
                        }
                      </small>
                    </div>

                    <div
                      className={
                        styles.auditCard
                      }
                    >
                      <div
                        className={`${styles.auditIcon} ${styles.neutral}`}
                      >
                        <Database
                          size={18}
                        />
                      </div>

                      <div>
                        <span>
                          Base value
                        </span>

                        <strong>
                          {formatNumber(
                            shapResult.base_value,
                            2
                          )}
                        </strong>
                      </div>

                      <small>
                        SHAP expected
                        value
                      </small>
                    </div>

                    <div
                      className={
                        styles.auditCard
                      }
                    >
                      <div
                        className={`${styles.auditIcon} ${styles.good}`}
                      >
                        <BrainCircuit
                          size={18}
                        />
                      </div>

                      <div>
                        <span>
                          Features explained
                        </span>

                        <strong>
                          {
                            shapResult.feature_count
                          }
                        </strong>
                      </div>

                      <small>
                        After preprocessing
                      </small>
                    </div>

                    <div
                      className={
                        styles.auditCard
                      }
                    >
                      <div
                        className={`${styles.auditIcon} ${styles.warning}`}
                      >
                        <Sparkles
                          size={18}
                        />
                      </div>

                      <div>
                        <span>
                          Model
                        </span>

                        <strong
                          style={{
                            fontSize:
                              "16px",
                          }}
                        >
                          {
                            shapResult.model_name
                          }
                        </strong>
                      </div>

                      <small>
                        Local SHAP
                        explanation
                      </small>
                    </div>
                  </div>

                  {/* =========================================
                      SHAP CONTRIBUTIONS
                  ========================================== */}

                  <div
                    className={
                      styles.importanceCard
                    }
                  >
                    <div
                      style={{
                        display:
                          "flex",
                        justifyContent:
                          "space-between",
                        alignItems:
                          "center",
                        gap: "16px",
                        marginBottom:
                          "20px",
                        paddingBottom:
                          "16px",
                        borderBottom:
                          "1px solid rgba(17, 23, 19, 0.08)",
                      }}
                    >
                      <div>
                        <strong
                          style={{
                            display:
                              "block",
                            fontSize:
                              "16px",
                            marginBottom:
                              "4px",
                          }}
                        >
                          Prediction
                          contributors
                        </strong>

                        <span
                          style={{
                            fontSize:
                              "12px",
                            opacity:
                              0.65,
                          }}
                        >
                          Positive values
                          push the
                          prediction up.
                          Negative values
                          push it down.
                        </span>
                      </div>

                      <span
                        className={
                          styles.modelReference
                        }
                      >
                        Row{" "}
                        {
                          shapResult.row_index
                        }
                      </span>
                    </div>

                    {shapResult.top_features.map(
                      (
                        item,
                        index
                      ) => {
                        const width =
                          (item.impact /
                            maxShapImpact) *
                          100;

                        const isPositive =
                          item.direction ===
                          "positive";

                        const isNegative =
                          item.direction ===
                          "negative";

                        return (
                          <div
                            key={`${item.feature}-${index}`}
                            style={{
                              display:
                                "grid",
                              gridTemplateColumns:
                                "minmax(150px, 1fr) minmax(160px, 2fr) 100px",
                              gap: "16px",
                              alignItems:
                                "center",
                              padding:
                                "12px 0",
                              borderBottom:
                                "1px solid rgba(17, 23, 19, 0.055)",
                            }}
                          >
                            <div
                              style={{
                                display:
                                  "flex",
                                alignItems:
                                  "center",
                                gap: "10px",
                                minWidth:
                                  0,
                              }}
                            >
                              <span
                                style={{
                                  fontSize:
                                    "11px",
                                  opacity:
                                    0.45,
                                  minWidth:
                                    "22px",
                                }}
                              >
                                {String(
                                  index +
                                    1
                                ).padStart(
                                  2,
                                  "0"
                                )}
                              </span>

                              {isPositive ? (
                                <TrendingUp
                                  size={
                                    15
                                  }
                                  style={{
                                    opacity:
                                      0.7,
                                  }}
                                />
                              ) : (
                                <TrendingDown
                                  size={
                                    15
                                  }
                                  style={{
                                    opacity:
                                      0.7,
                                  }}
                                />
                              )}

                              <strong
                                style={{
                                  fontSize:
                                    "13px",
                                  overflow:
                                    "hidden",
                                  textOverflow:
                                    "ellipsis",
                                  whiteSpace:
                                    "nowrap",
                                }}
                                title={
                                  item.feature
                                }
                              >
                                {
                                  item.feature
                                }
                              </strong>
                            </div>

                            <div
                              style={{
                                position:
                                  "relative",
                                height:
                                  "9px",
                                background:
                                  "rgba(17, 23, 19, 0.07)",
                                borderRadius:
                                  "999px",
                                overflow:
                                  "hidden",
                              }}
                            >
                              <div
                                style={{
                                  width: `${Math.max(
                                    width,
                                    2
                                  )}%`,
                                  height:
                                    "100%",
                                  borderRadius:
                                    "999px",
                                  background:
                                    isPositive
                                      ? "#173B32"
                                      : "#8C5B4D",
                                  transition:
                                    "width 500ms ease",
                                }}
                              />
                            </div>

                            <span
                              style={{
                                textAlign:
                                  "right",
                                fontWeight:
                                  700,
                                fontSize:
                                  "13px",
                                fontVariantNumeric:
                                  "tabular-nums",
                                color:
                                  isPositive
                                    ? "#173B32"
                                    : isNegative
                                      ? "#8C5B4D"
                                      : "#111713",
                              }}
                            >
                              {isPositive
                                ? "+"
                                : ""}
                              {formatNumber(
                                item.shap_value,
                                2
                              )}
                            </span>
                          </div>
                        );
                      }
                    )}
                  </div>

                  {/* =========================================
                      SHAP INTERPRETATION
                  ========================================== */}

                  <div
                    style={{
                      display:
                        "grid",
                      gridTemplateColumns:
                        "1fr 1fr",
                      gap: "16px",
                      marginTop:
                        "18px",
                    }}
                  >
                    <div
                      style={{
                        padding:
                          "20px",
                        borderRadius:
                          "18px",
                        background:
                          "rgba(23, 59, 50, 0.055)",
                        border:
                          "1px solid rgba(23, 59, 50, 0.10)",
                      }}
                    >
                      <div
                        style={{
                          display:
                            "flex",
                          alignItems:
                            "center",
                          gap: "8px",
                          marginBottom:
                            "9px",
                          fontWeight:
                            700,
                          fontSize:
                            "13px",
                        }}
                      >
                        <TrendingUp
                          size={16}
                        />

                        Positive drivers
                      </div>

                      <p
                        style={{
                          margin: 0,
                          fontSize:
                            "13px",
                          lineHeight:
                            1.6,
                          opacity:
                            0.72,
                        }}
                      >
                        These features
                        contributed
                        positively to
                        the selected
                        prediction.
                        Their SHAP
                        values move the
                        prediction
                        upward relative
                        to the model's
                        base value.
                      </p>
                    </div>

                    <div
                      style={{
                        padding:
                          "20px",
                        borderRadius:
                          "18px",
                        background:
                          "rgba(140, 91, 77, 0.055)",
                        border:
                          "1px solid rgba(140, 91, 77, 0.10)",
                      }}
                    >
                      <div
                        style={{
                          display:
                            "flex",
                          alignItems:
                            "center",
                          gap: "8px",
                          marginBottom:
                            "9px",
                          fontWeight:
                            700,
                          fontSize:
                            "13px",
                        }}
                      >
                        <TrendingDown
                          size={16}
                        />

                        Negative drivers
                      </div>

                      <p
                        style={{
                          margin: 0,
                          fontSize:
                            "13px",
                          lineHeight:
                            1.6,
                          opacity:
                            0.72,
                        }}
                      >
                        These features
                        contributed
                        negatively to
                        the selected
                        prediction.
                        Their SHAP
                        values move the
                        prediction
                        downward relative
                        to the model's
                        base value.
                      </p>
                    </div>
                  </div>
                </>
              )}
            </section>

            {/* =================================================
                NEXT INTELLIGENCE
            ================================================== */}

            <section
              className={
                styles.nextSection
              }
            >
              <div
                className={
                  styles.nextIcon
                }
              >
                <Sparkles
                  size={22}
                />
              </div>

              <div>
                <span>
                  Intelligence layer
                </span>

                <h2>
                  Understand individual
                  predictions with SHAP.
                </h2>

                <p>
                  AegisAI now combines
                  model performance,
                  feature importance,
                  and local prediction
                  explanations.
                </p>
              </div>

              <div
                className={
                  styles.comingSoon
                }
              >
                Active
              </div>
            </section>
          </>
        )}

        {/* =====================================================
            EMPTY STATE
        ====================================================== */}

        {!result && (
          <section
            className={
              styles.emptyState
            }
          >
            <div
              className={
                styles.emptyIllustration
              }
            >
              <BrainCircuit
                size={34}
              />
            </div>

            <span>
              MODEL LAB READY
            </span>

            <h2>
              Your models are
              waiting.
            </h2>

            <p>
              Select a target
              column and start
              training. AegisAI
              will compare multiple
              algorithms on the
              same held-out test
              set.
            </p>

            <div
              className={
                styles.emptyStats
              }
            >
              <div>
                <strong>
                  {info.rows.toLocaleString()}
                </strong>

                <span>
                  rows
                </span>
              </div>

              <div>
                <strong>
                  {info.columns}
                </strong>

                <span>
                  columns
                </span>
              </div>

              <div>
                <strong>
                  {
                    info.numeric_columns
                      .length
                  }
                </strong>

                <span>
                  numeric
                </span>
              </div>

              <div>
                <strong>
                  {
                    info
                      .categorical_columns
                      .length
                  }
                </strong>

                <span>
                  categorical
                </span>
              </div>
            </div>
          </section>
        )}

        {/* =====================================================
            FOOTER
        ====================================================== */}

        <footer
          className={
            styles.footer
          }
        >
          <span>
            AegisAI · Autonomous
            Data Intelligence
          </span>

          <span>
            ML Engine · Verified
            Test Metrics · SHAP
            Explainability
          </span>
        </footer>
      </div>
    </main>
  );
}
