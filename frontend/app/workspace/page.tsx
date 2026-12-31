"use client";
import "./workspace.css";
import { getAuthHeaders } from "@/lib/auth";
import ModelLabCard from "./ModelLabCard";
import { useRouter } from "next/navigation";
import { logout, getCurrentUser } from "@/lib/auth";
import DecisionCenterCard from "./DecisionCenterCard";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  FileBarChart2,
  BarChart3,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  Layers3,
  Loader2,
  ShieldCheck,
  Sparkles,
  Table2,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useEffect, useMemo, useState } from "react";

type AnyObject = Record<string, any>;

type DatasetData = {
  profile: AnyObject | null;
  summary: AnyObject | null;
  quality: AnyObject | null;
  eda: AnyObject | null;
  anomalies: AnyObject | null;
};

type CategoryDatum = {
  name: string;
  value: number;
};

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000";

function formatNumber(value: any) {
  if (value === null || value === undefined) {
    return "—";
  }

  const number = Number(value);

  if (Number.isNaN(number)) {
    return String(value);
  }

  return number.toLocaleString("en-IN");
}

function formatDecimal(value: any) {
  if (value === null || value === undefined) {
    return "—";
  }

  const number = Number(value);

  if (Number.isNaN(number)) {
    return String(value);
  }

  return number.toFixed(2);
}

function MetricCard({
  label,
  value,
  description,
  icon,
}: {
  label: string;
  value: string;
  description: string;
  icon: React.ReactNode;
}) {
  return (
    <div className="workspace-metric-card">
      <div className="workspace-metric-icon">
        {icon}
      </div>

      <div className="workspace-metric-label">
        {label}
      </div>

      <div className="workspace-metric-value">
        {value}
      </div>

      <div className="workspace-metric-description">
        {description}
      </div>
    </div>
  );
}

function SectionHeader({
  eyebrow,
  title,
  description,
}: {
  eyebrow: string;
  title: string;
  description: string;
}) {
  return (
    <div className="workspace-section-header">
      <div>
        <div className="workspace-eyebrow">
          {eyebrow}
        </div>

        <h2>{title}</h2>
      </div>

      <p>{description}</p>
    </div>
  );
}

export default function WorkspacePage() {
  const router = useRouter();

const [userName, setUserName] = useState("");
  const [datasetId, setDatasetId] =
    useState<string | null>(null);
useEffect(() => {
  getCurrentUser()
    .then((user) => {
      setUserName(user.name);
    })
    .catch(() => {
      logout();
      router.replace("/login");
    });
}, [router]);
  const [data, setData] = useState<DatasetData>({
    profile: null,
    summary: null,
    quality: null,
    eda: null,
    anomalies: null,
  });

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  /*
   * Read the dataset ID from the browser URL.
   *
   * We intentionally do this inside useEffect instead of
   * useSearchParams() so Next.js does not require a
   * Suspense boundary during static prerendering.
   */
  useEffect(() => {
    const params = new URLSearchParams(
      window.location.search
    );

    const id = params.get("id");

    setDatasetId(id);
  }, []);

  /*
   * Load all verified dataset analysis from FastAPI.
   */
  useEffect(() => {
    if (!datasetId) {
      return;
    }

    async function loadWorkspace() {
      try {
        setLoading(true);
        setError("");
      const authHeaders = getAuthHeaders();

      const [
        profileResponse,
        summaryResponse,
        qualityResponse,
        edaResponse,
        anomalyResponse,
      ] = await Promise.all([
        fetch(
          `${API_BASE}/datasets/${datasetId}/profile`,
          {
            headers: authHeaders,
          }
        ),

        fetch(
          `${API_BASE}/datasets/${datasetId}/analytics/summary`,
          {
            headers: authHeaders,
          }
        ),

        fetch(
          `${API_BASE}/datasets/${datasetId}/quality`,
          {
            headers: authHeaders,
          }
        ),

        fetch(
          `${API_BASE}/datasets/${datasetId}/eda`,
          {
            headers: authHeaders,
          }
        ),

        fetch(
          `${API_BASE}/datasets/${datasetId}/anomalies`,
          {
            headers: authHeaders,
          }
        ),
      ]);

        const responses = [
          profileResponse,
          summaryResponse,
          qualityResponse,
          edaResponse,
          anomalyResponse,
        ];

        const failedResponse = responses.find(
          (response) => !response.ok
        );

        if (failedResponse) {
          const body = await failedResponse.text();

          throw new Error(
            `Backend request failed (${failedResponse.status}). ${body}`
          );
        }

        const [
          profile,
          summary,
          quality,
          eda,
          anomalies,
        ] = await Promise.all(
          responses.map((response) => response.json())
        );

        setData({
          profile,
          summary,
          quality,
          eda,
          anomalies,
        });
      } catch (err) {
        console.error(err);

        setError(
          err instanceof Error
            ? err.message
            : "Unable to load dataset analysis."
        );
      } finally {
        setLoading(false);
      }
    }

    loadWorkspace();
  }, [datasetId]);

  const correlationData = useMemo(() => {
    const matrix =
      data.eda?.correlation_matrix;

    if (!matrix) {
      return [];
    }

    const columns = Object.keys(matrix);

    if (columns.length === 0) {
      return [];
    }

    const firstColumn = columns[0];

    const values = Object.entries(
      matrix[firstColumn] || {}
    )
      .map(([name, value]) => ({
        name,
        correlation: Number(value),
      }))
      .filter(
        (item) =>
          !Number.isNaN(item.correlation)
      );

    return values;
  }, [data.eda]);

  const categoryData = useMemo<CategoryDatum[]>(() => {
    const categories =
      data.eda?.categorical_analysis;

    if (!categories) {
      return [];
    }

    const firstColumn =
      Object.keys(categories)[0];

    if (!firstColumn) {
      return [];
    }

    return (
      categories[firstColumn] || []
    )
      .slice(0, 6)
      .map((item: AnyObject) => ({
        name: String(item.value),
        value: Number(item.count),
      }));
  }, [data.eda]);

  const rows =
    data.summary?.rows ??
    data.profile?.rows ??
    data.eda?.rows ??
    0;

  const columns =
    data.summary?.columns ??
    data.profile?.columns ??
    data.eda?.columns ??
    0;

  const numericColumns =
    data.summary?.numeric_columns ??
    data.eda?.numeric_columns ??
    [];

  const categoricalColumns =
    data.summary?.categorical_columns ??
    data.eda?.categorical_columns ??
    [];

  const qualityScore =
    data.quality?.quality_score ??
    data.quality?.score ??
    0;

  const anomalies =
    data.anomalies?.anomalies ?? 0;

  const missingValues =
    data.quality?.total_missing_values ??
    data.quality?.missing_values ??
    data.quality?.total_missing ??
    0;

  const duplicateRows =
    data.quality?.duplicate_rows ??
    data.quality?.duplicates ??
    0;

  const datasetName =
    data.profile?.file_name ||
    data.profile?.dataset_name ||
    data.summary?.file_name ||
    `Dataset #${datasetId}`;

  const hasData =
    !loading &&
    !error &&
    data.summary !== null;

  return (
    <main className="workspace-page">
      {/* TOP BAR */}

      <header className="workspace-topbar">
        <div className="workspace-brand">
          <div className="workspace-brand-mark">
            A
          </div>

          <div>
            <div className="workspace-brand-name">
              AegisAI
            </div>

            <div className="workspace-brand-subtitle">
              Intelligence workspace
            </div>
          </div>
        </div>

   <div className="workspace-status">
  <span className="workspace-status-dot" />
  ANALYSIS ONLINE
</div>

<div className="workspace-user-actions">
  <button
    type="button"
    onClick={() => router.push("/workspace/datasets")}
    style={{ display: "inline-flex", alignItems: "center", gap: 8, whiteSpace: "nowrap" }}
  >
    <Database size={16} aria-hidden="true" />
    My Workspace
  </button>

  <span>{userName || "Account"}</span>

  <button
    type="button"
    onClick={() => {
      logout();
      router.replace("/login");
    }}
  >
    Logout
  </button>
</div>
      </header>

      {/* HERO */}

      <section className="workspace-hero">
        <div className="workspace-hero-copy">
          <div className="workspace-eyebrow">
            DATASET / {datasetId || "—"}
          </div>

          <h1>
            Your data,
            <br />
            <span>understood.</span>
          </h1>

          <p>
            AegisAI has converted your uploaded
            dataset into a structured intelligence
            workspace.
          </p>
        </div>

        <div className="workspace-dataset-card">
          <div className="workspace-dataset-icon">
            <FileSpreadsheet size={28} />
          </div>

          <div>
            <div className="workspace-dataset-label">
              ACTIVE DATASET
            </div>

            <div className="workspace-dataset-name">
              {datasetName}
            </div>
          </div>

          <div className="workspace-dataset-check">
            <CheckCircle2 size={20} />
          </div>
        </div>
      </section>

      {/* LOADING */}

      {loading && (
        <section className="workspace-loading">
          <Loader2
            size={28}
            className="workspace-spin"
          />

          <div>
            <strong>
              Investigating your dataset
            </strong>

            <span>
              Running profiling, quality analysis,
              EDA and anomaly detection...
            </span>
          </div>
        </section>
      )}

      {/* ERROR */}

      {!loading && error && (
        <section className="workspace-error">
          <AlertTriangle size={28} />

          <div>
            <strong>
              Dataset analysis could not be loaded
            </strong>

            <p>{error}</p>

            <p>
              Make sure the FastAPI backend is
              running on {API_BASE}.
            </p>
          </div>
        </section>
      )}

      {/* ACTUAL DATA */}

      {hasData && (
        <>
          {/* OVERVIEW */}

          <section className="workspace-section">
            <SectionHeader
              eyebrow="01 / DATASET OVERVIEW"
              title="What is inside?"
              description="AegisAI has profiled the uploaded dataset and extracted its core structure."
            />

            <div className="workspace-metrics-grid">
              <MetricCard
                label="ROWS"
                value={formatNumber(rows)}
                description="Records detected"
                icon={<Table2 size={21} />}
              />

              <MetricCard
                label="COLUMNS"
                value={formatNumber(columns)}
                description="Fields detected"
                icon={<Layers3 size={21} />}
              />

              <MetricCard
                label="QUALITY"
                value={`${formatDecimal(
                  qualityScore
                )}%`}
                description="Overall data health"
                icon={
                  <ShieldCheck size={21} />
                }
              />

              <MetricCard
                label="ANOMALIES"
                value={formatNumber(anomalies)}
                description={
                  data.anomalies?.available
                    ? "Model-flagged records"
                    : "Detection unavailable"
                }
                icon={
                  <AlertTriangle size={21} />
                }
              />
            </div>
          </section>

          {/* PROFILE */}

          <section className="workspace-section workspace-profile-section">
            <SectionHeader
              eyebrow="02 / DATA PROFILE"
              title="Know your columns."
              description="The structure of your dataset, separated into analytical field types."
            />

            <div className="workspace-profile-grid">
              <div className="workspace-profile-card">
                <div className="workspace-profile-card-top">
                  <TrendingUp size={22} />

                  <span>
                    NUMERIC FIELDS
                  </span>
                </div>

                <div className="workspace-field-list">
                  {numericColumns.length > 0 ? (
                    numericColumns.map(
                      (column: string) => (
                        <div
                          className="workspace-field"
                          key={column}
                        >
                          <span>{column}</span>

                          <small>NUM</small>
                        </div>
                      )
                    )
                  ) : (
                    <div className="workspace-empty">
                      No numeric columns detected.
                    </div>
                  )}
                </div>
              </div>

              <div className="workspace-profile-card">
                <div className="workspace-profile-card-top">
                  <Database size={22} />

                  <span>
                    CATEGORICAL FIELDS
                  </span>
                </div>

                <div className="workspace-field-list">
                  {categoricalColumns.length > 0 ? (
                    categoricalColumns.map(
                      (column: string) => (
                        <div
                          className="workspace-field"
                          key={column}
                        >
                          <span>{column}</span>

                          <small>CAT</small>
                        </div>
                      )
                    )
                  ) : (
                    <div className="workspace-empty">
                      No categorical columns detected.
                    </div>
                  )}
                </div>
              </div>
            </div>
          </section>

          {/* DATA HEALTH */}

          <section className="workspace-section">
            <SectionHeader
              eyebrow="03 / DATA HEALTH"
              title="How clean is it?"
              description="Before modeling or decision-making, AegisAI checks the structural health of your data."
            />

            <div className="workspace-health-grid">
              <div className="workspace-health-card">
                <div className="workspace-health-icon">
                  <CheckCircle2 size={22} />
                </div>

                <div>
                  <span>
                    MISSING VALUES
                  </span>

                  <strong>
                    {formatNumber(
                      missingValues
                    )}
                  </strong>

                  <p>
                    Missing cells detected
                    across the dataset.
                  </p>
                </div>
              </div>

              <div className="workspace-health-card">
                <div className="workspace-health-icon">
                  <Table2 size={22} />
                </div>

                <div>
                  <span>
                    DUPLICATE ROWS
                  </span>

                  <strong>
                    {formatNumber(
                      duplicateRows
                    )}
                  </strong>

                  <p>
                    Duplicate records identified
                    during quality analysis.
                  </p>
                </div>
              </div>

              <div className="workspace-health-card">
                <div className="workspace-health-icon">
                  <ShieldCheck size={22} />
                </div>

                <div>
                  <span>
                    QUALITY SCORE
                  </span>

                  <strong>
                    {formatDecimal(
                      qualityScore
                    )}
                    %
                  </strong>

                  <p>
                    Composite quality assessment
                    from the analysis engine.
                  </p>
                </div>
              </div>
            </div>
          </section>

          {/* EXPLORATORY ANALYSIS */}

          <section className="workspace-section">
            <SectionHeader
              eyebrow="04 / EXPLORATORY ANALYSIS"
              title="Let the patterns surface."
              description="Verified statistical relationships and category distributions from the uploaded dataset."
            />

            <div className="workspace-charts-grid">
              {/* CORRELATION */}

              <div className="workspace-chart-card">
                <div className="workspace-chart-heading">
                  <div>
                    <span>
                      CORRELATION MATRIX
                    </span>

                    <h3>
                      Numeric relationships
                    </h3>
                  </div>

                  <BarChart3 size={22} />
                </div>

                {correlationData.length > 0 ? (
                  <div className="workspace-chart">
                    <ResponsiveContainer
                      width="100%"
                      height={320}
                    >
                      <BarChart
                        data={correlationData}
                      >
                        <CartesianGrid
                          strokeDasharray="3 3"
                          vertical={false}
                        />

                        <XAxis
                          dataKey="name"
                          tick={{
                            fontSize: 12,
                          }}
                        />

                        <YAxis
                          domain={[-1, 1]}
                          tick={{
                            fontSize: 12,
                          }}
                        />

                        <Tooltip />

                        <Bar
                          dataKey="correlation"
                          radius={[
                            5,
                            5,
                            0,
                            0,
                          ]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <div className="workspace-chart-empty">
                    <BarChart3 size={34} />

                    <span>
                      Correlation analysis requires
                      at least two numeric columns.
                    </span>
                  </div>
                )}
              </div>

              {/* CATEGORY DISTRIBUTION */}

              <div className="workspace-chart-card">
                <div className="workspace-chart-heading">
                  <div>
                    <span>
                      CATEGORY DISTRIBUTION
                    </span>

                    <h3>
                      Categorical composition
                    </h3>
                  </div>

                  <Database size={22} />
                </div>

                {categoryData.length > 0 ? (
                  <div className="workspace-chart-pie">
                    <ResponsiveContainer
                      width="100%"
                      height={320}
                    >
                      <PieChart>
                        <Pie
                          data={categoryData}
                          dataKey="value"
                          nameKey="name"
                          cx="50%"
                          cy="50%"
                          outerRadius={110}
                          innerRadius={55}
                          paddingAngle={3}
                        >
                          {categoryData.map(
                            (
                              entry,
                              index
                            ) => (
                              <Cell
                                key={`${entry.name}-${index}`}
                              />
                            )
                          )}
                        </Pie>

                        <Tooltip />
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <div className="workspace-chart-empty">
                    <Database size={34} />

                    <span>
                      No categorical distribution
                      is available.
                    </span>
                  </div>
                )}
              </div>
            </div>
          </section>

          {/* ANOMALY INTELLIGENCE */}

          <section className="workspace-section">
            <div className="workspace-anomaly-banner">
              <div className="workspace-anomaly-symbol">
                <AlertTriangle size={30} />
              </div>

              <div className="workspace-anomaly-content">
                <div className="workspace-eyebrow">
                  05 / ANOMALY INTELLIGENCE
                </div>

                <h2>
                  {data.anomalies?.available
                    ? `${formatNumber(
                        anomalies
                      )} records flagged for review.`
                    : "Anomaly detection needs more data."}
                </h2>

                <p>
                  {data.anomalies?.available
                    ? "Isolation Forest identified records that differ from the learned numerical pattern. These are model-flagged observations and should be reviewed rather than automatically treated as errors."
                    : data.anomalies?.message ||
                      "The current dataset does not contain enough numerical data for reliable anomaly detection."}
                </p>
              </div>
            </div>
          </section>

          {/* ADVANCED ANOMALY INVESTIGATION */}

          <section className="workspace-section workspace-investigation-section">
            <div className="workspace-investigation-card">
              <div className="workspace-investigation-symbol">
                <AlertTriangle size={30} />
              </div>

              <div className="workspace-investigation-copy">
                <div className="workspace-eyebrow">
                  06 / ADVANCED ANOMALY INVESTIGATION
                </div>

                <h2>
                  Go beyond
                  <br />
                  <span>the anomaly count.</span>
                </h2>

                <p>
                  Investigate model-flagged records one by one. AegisAI
                  ranks anomaly severity, identifies the strongest feature
                  signals and shows the underlying record evidence.
                </p>

                <div className="workspace-investigation-points">
                  <span>Severity ranking</span>
                  <span>Top anomaly drivers</span>
                  <span>Record evidence</span>
                  <span>Investigation queue</span>
                </div>
              </div>

              <a
                className="workspace-investigation-button"
                href={`/workspace/anomalies?id=${datasetId}`}
              >
                Open Investigation
                <ArrowUpRight size={19} />
              </a>
            </div>
          </section>

          {/* INTELLIGENCE REPORT */}

          <section className="workspace-section workspace-report-section">
            <div className="workspace-report-card">
              <div className="workspace-report-symbol">
                <FileBarChart2 size={30} />
              </div>

              <div className="workspace-report-copy">
                <div className="workspace-eyebrow">
                  07 / INTELLIGENCE REPORT
                </div>

                <h2>
                  Turn the evidence
                  <br />
                  <span>into a decision brief.</span>
                </h2>

                <p>
                  Generate an automated report from the verified dataset
                  analysis, including quality signals, statistics,
                  correlations and anomaly intelligence. Download the
                  complete report as a professional PDF.
                </p>

                <div className="workspace-report-points">
                  <span>Executive summary</span>
                  <span>Data quality</span>
                  <span>Statistical findings</span>
                  <span>Anomaly intelligence</span>
                </div>
              </div>

              <a
                className="workspace-report-button"
                href={`/workspace/report?id=${datasetId}`}
              >
                Open Report Studio
                <ArrowUpRight size={19} />
              </a>
            </div>
          </section>


          {/* FORECAST STUDIO */}

          <section className="workspace-section workspace-forecast-section">
            <div className="workspace-forecast-card">
              <div className="workspace-forecast-symbol">
                <TrendingUp size={30} />
              </div>

              <div className="workspace-forecast-copy">
                <div className="workspace-eyebrow">
                  08 / FORECASTING
                </div>

                <h2>
                  See what the
                  <br />
                  <span>trend suggests next.</span>
                </h2>

                <p>
                  Turn dated observations into a verified time-series
                  forecast. AegisAI evaluates the forecasting approach
                  on held-out periods before projecting the requested horizon.
                </p>

                <div className="workspace-forecast-points">
                  <span>Time-series modeling</span>
                  <span>Holdout validation</span>
                  <span>Forecast horizon</span>
                  <span>Trend intelligence</span>
                </div>
              </div>

              <a
                className="workspace-forecast-button"
                href={`/workspace/forecast?id=${datasetId}`}
              >
                Open Forecast Studio
                <ArrowUpRight size={19} />
              </a>
            </div>
          </section>

          {/* AI ANALYST */}

          <section className="workspace-section workspace-ai-section">
            <div className="workspace-ai-card">
              <div className="workspace-ai-symbol">
                <Sparkles size={30} />
              </div>

              <div className="workspace-ai-copy">
                <div className="workspace-eyebrow">
                  09 / AI ANALYST
                </div>

                <h2>
                  Ask your dataset
                  <br />
                  anything.
                </h2>

                <p>
                  AegisAI can investigate your data
                  using verified analytical tools before
                  Gemini explains the findings in natural
                  language.
                </p>
              </div>

              <a
                className="workspace-ai-button"
                href={`/workspace/analyst?id=${datasetId}`}
              >
                Open AI Analyst
                <ArrowUpRight size={19} />
              </a>
            </div>
          </section>

          {/* DATA CLEANING */}

          <section className="workspace-section workspace-clean-section">
            <div className="workspace-clean-card">
              <div className="workspace-clean-symbol">
                <ShieldCheck size={30} />
              </div>

              <div className="workspace-clean-copy">
                <div className="workspace-eyebrow">
                  10 / DATA CLEANING
                </div>

                <h2>
                  Fix the data.
                  <br />
                  <span>Keep the evidence.</span>
                </h2>

                <p>
                  Review missing values, duplicates and
                  numerical outliers. Preview every change
                  before creating a clean dataset.
                </p>

                <div className="workspace-clean-points">
                  <span>Missing values</span>
                  <span>Duplicate rows</span>
                  <span>Outlier handling</span>
                  <span>Column exclusion</span>
                </div>
              </div>

              <a
                className="workspace-clean-button"
                href={`/workspace/clean?id=${datasetId}`}
              >
                Open Cleaning Studio
                <ArrowUpRight size={19} />
              </a>
            </div>
          </section>
          {/* DECISION CENTER */}
{/* MODEL LAB */}

<section className="workspace-section workspace-clean-section">
  <div className="workspace-clean-card">
    <div className="workspace-clean-symbol">
      <Database size={30} />
    </div>

    <div className="workspace-clean-copy">
      <div className="workspace-eyebrow">
        11 / MACHINE LEARNING
      </div>

      <h2>
        Train the models.
        <br />
        <span>Understand the predictions.</span>
      </h2>

      <p>
        Train multiple machine-learning models, compare
        their performance, inspect feature importance
        and understand predictions using SHAP.
      </p>

      <div className="workspace-clean-points">
        <span>Model training</span>
        <span>Performance comparison</span>
        <span>Feature importance</span>
        <span>SHAP explainability</span>
      </div>
    </div>

    <a
      className="workspace-clean-button"
      href={`/workspace/ml?id=${datasetId}`}
    >
      Open Model Lab
      <ArrowUpRight size={19} />
    </a>
  </div>
</section>

{/* MODEL PERFORMANCE */}

<section className="workspace-section workspace-clean-section">
  <div className="workspace-clean-card">
    <div className="workspace-clean-symbol">
      <BarChart3 size={30} />
    </div>

    <div className="workspace-clean-copy">
      <div className="workspace-eyebrow">
        12 / MODEL INTELLIGENCE
      </div>

      <h2>
        Evaluate your models.
        <br />
        <span>Understand their errors.</span>
      </h2>

      <p>
        Inspect model accuracy, actual versus predicted values,
        residuals, error distribution and high-error predictions
        for your currently selected dataset.
      </p>

      <div className="workspace-clean-points">
        <span>Model evaluation</span>
        <span>MAE, RMSE and R²</span>
        <span>Error analysis</span>
        <span>Outlier predictions</span>
      </div>
    </div>

    <a
      className="workspace-clean-button"
      href={`/workspace/model-performance?id=${datasetId}`}
    >
      Open Model Performance
      <ArrowUpRight size={19} />
    </a>
  </div>
</section>

{/* MODEL COMPARISON */}
<section className="workspace-section workspace-clean-section">
  <div className="workspace-clean-card">
    <div className="workspace-clean-symbol">
      <Layers3 size={30} />
    </div>

    <div className="workspace-clean-copy">
      <div className="workspace-eyebrow">
        12 / MODEL INTELLIGENCE
      </div>

      <h2>
        Compare your models.
        <br />
        <span>Choose with evidence.</span>
      </h2>

      <p>
        Compare saved training experiments side by side, review their
        performance metrics and identify the model that best fits your task.
      </p>

      <div className="workspace-clean-points">
        <span>Model performance</span>
        <span>MAE and RMSE</span>
        <span>R² comparison</span>
        <span>Experiment history</span>
      </div>
    </div>

    <a
      className="workspace-clean-button"
      href={`/workspace/model-compare?id=${datasetId}`}
    >
      Open Model Compare
      <ArrowUpRight size={19} />
    </a>
  </div>
</section>

{/* MODEL MONITORING */}
<section className="workspace-section workspace-clean-section">
  <div className="workspace-clean-card">
    <div className="workspace-clean-symbol">
      <Activity size={30} />
    </div>

    <div className="workspace-clean-copy">
      <div className="workspace-eyebrow">
        13 / MODEL OPERATIONS
      </div>

      <h2>
        Monitor model health.
        <br />
        <span>Stay ahead of drift.</span>
      </h2>

      <p>
        Track model performance, inspect monitoring signals and review
        prediction behaviour over time to identify potential model degradation.
      </p>

      <div className="workspace-clean-points">
        <span>Model health</span>
        <span>Performance tracking</span>
        <span>Drift signals</span>
        <span>Prediction monitoring</span>
      </div>
    </div>

    <a
      className="workspace-clean-button"
      href={`/workspace/model-monitoring?id=${datasetId}`}
    >
      Open Model Monitoring
      <ArrowUpRight size={19} />
    </a>
  </div>
</section>

{/* DECISION CENTER */}
<DecisionCenterCard datasetId={datasetId} />
        </>
      )}
    </main>
  );
}
