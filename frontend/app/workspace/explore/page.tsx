"use client";

import {
  ArrowLeft,
  BarChart3,
  Database,
  FileSpreadsheet,
  Hash,
  Layers3,
  Sparkles,
  Table2,
  TrendingUp,
} from "lucide-react";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { useEffect, useMemo, useState } from "react";

import styles from "./explore.module.css";
import { getAuthHeaders } from "@/lib/auth";

type AnyObject = Record<string, any>;

type ExploreData = {
  summary: AnyObject | null;
  eda: AnyObject | null;
};

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000";

function formatNumber(value: any) {
  if (
    value === null ||
    value === undefined
  ) {
    return "—";
  }

  const number = Number(value);

  if (Number.isNaN(number)) {
    return String(value);
  }

  return number.toLocaleString("en-IN");
}

function formatDecimal(value: any) {
  if (
    value === null ||
    value === undefined
  ) {
    return "—";
  }

  const number = Number(value);

  if (Number.isNaN(number)) {
    return String(value);
  }

  return number.toFixed(2);
}

function isIdentifierColumn(column: string) {
  const normalized = column
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]/g, "");

  return (
    normalized === "id" ||
    normalized.endsWith("id") ||
    normalized.includes("identifier") ||
    normalized.includes("uuid")
  );
}

export default function ExplorePage() {
  const [datasetId, setDatasetId] =
    useState<string | null>(null);

  const [data, setData] =
    useState<ExploreData>({
      summary: null,
      eda: null,
    });

  const [selectedNumeric, setSelectedNumeric] =
    useState("");

  const [selectedCategorical, setSelectedCategorical] =
    useState("");

  const [activeView, setActiveView] =
    useState<"numeric" | "categorical">(
      "numeric"
    );

  const [loading, setLoading] =
    useState(true);

  const [error, setError] =
    useState("");

  useEffect(() => {
    const params = new URLSearchParams(
      window.location.search
    );

    const id = params.get("id");

    setDatasetId(id);
  }, []);

  useEffect(() => {
    if (!datasetId) {
      return;
    }

    async function loadExploreData() {
      try {
        setLoading(true);
        setError("");

        const [
          summaryResponse,
          edaResponse,
        ] = await Promise.all([
          fetch(
            `${API_BASE}/datasets/${datasetId}/analytics/summary`,
            { headers: getAuthHeaders() }
          ),
          fetch(
            `${API_BASE}/datasets/${datasetId}/eda`,
            { headers: getAuthHeaders() }
          ),
        ]);

        if (!summaryResponse.ok) {
          throw new Error(
            `Summary request failed: ${summaryResponse.status}`
          );
        }

        if (!edaResponse.ok) {
          throw new Error(
            `EDA request failed: ${edaResponse.status}`
          );
        }

        const [
          summary,
          eda,
        ] = await Promise.all([
          summaryResponse.json(),
          edaResponse.json(),
        ]);

        setData({
          summary,
          eda,
        });

        const numeric =
          summary?.numeric_columns || [];

        const categorical =
          summary?.categorical_columns || [];

        const usableCategorical = categorical.filter(
          (column: string) =>
            !isIdentifierColumn(column)
        );

        if (numeric.length > 0) {
          setSelectedNumeric(numeric[0]);
        }

        if (usableCategorical.length > 0) {
          setSelectedCategorical(
            usableCategorical[0]
          );
          setActiveView("categorical");
        } else if (numeric.length > 0) {
          setSelectedCategorical("");
          setActiveView("numeric");
        } else {
          setSelectedCategorical("");
          setActiveView("categorical");
        }
      } catch (err) {
        console.error(err);

        setError(
          err instanceof Error
            ? err.message
            : "Unable to load exploration data."
        );
      } finally {
        setLoading(false);
      }
    }

    loadExploreData();
  }, [datasetId]);

  const numericColumns =
    data.summary?.numeric_columns || [];

  const categoricalColumns =
    data.summary?.categorical_columns || [];

  const usableCategoricalColumns =
    categoricalColumns.filter(
      (column: string) =>
        !isIdentifierColumn(column)
    );

  const otherColumnsCount = Math.max(
    0,
    Number(data.summary?.columns || 0) -
      numericColumns.length -
      categoricalColumns.length
  );

  const numericAnalysis =
    data.eda?.numeric_analysis || {};

  const numericDistributions =
    data.eda?.numeric_distributions || {};

  const categoricalAnalysis =
    data.eda?.categorical_analysis || {};

  const selectedNumericStats =
    numericAnalysis[selectedNumeric] || null;

  const selectedDistribution =
    numericDistributions[selectedNumeric] ||
    [];

  const numericChartData = useMemo(() => {
    return selectedDistribution.map(
      (item: AnyObject) => ({
        range: String(item.range),
        count: Number(item.count),
      })
    );
  }, [selectedDistribution]);

  const selectedCategories =
    categoricalAnalysis[
      selectedCategorical
    ] || [];

  const categoricalChartData = useMemo(() => {
    return selectedCategories
      .slice(0, 10)
      .map((item: AnyObject) => ({
        value: String(item.value),
        count: Number(item.count),
      }));
  }, [selectedCategories]);

  const correlationMatrix =
    data.eda?.correlation_matrix || {};

  const correlationData = useMemo(() => {
    if (!selectedNumeric) {
      return [];
    }

    return Object.entries(
      correlationMatrix[selectedNumeric] || {}
    )
      .map(([column, value]) => ({
        column,
        correlation: Number(value),
      }))
      .filter(
        (item) =>
          !Number.isNaN(item.correlation)
      );
  }, [
    correlationMatrix,
    selectedNumeric,
  ]);

  const rows =
    data.summary?.rows || 0;

  const columns =
    data.summary?.columns || 0;

  return (
    <main className={styles.page}>
      {/* HEADER */}

      <header className={styles.header}>
        <div className={styles.brand}>
          <div className={styles.brandMark}>
            A
          </div>

          <div>
            <div className={styles.brandName}>
              AegisAI
            </div>

            <div className={styles.brandSubtitle}>
              Explore
            </div>
          </div>
        </div>

        <div className={styles.headerRight}>
          <span className={styles.statusDot} />
          LIVE DATA ANALYSIS
        </div>
      </header>

      {/* HERO */}

      <section className={styles.hero}>
        <div>
          <div className={styles.eyebrow}>
            DATA EXPLORATION /{" "}
            {datasetId || "—"}
          </div>

          <h1>
            Explore the
            <br />
            <span>patterns.</span>
          </h1>

          <p>
            Move through your dataset column by
            column. AegisAI exposes verified
            statistics, distributions and
            relationships without hiding the
            underlying numbers.
          </p>
        </div>

        <div className={styles.datasetBadge}>
          <FileSpreadsheet size={22} />

          <div>
            <span>ACTIVE DATASET</span>
            <strong>
              Dataset #{datasetId}
            </strong>
          </div>
        </div>
      </section>

      {/* LOADING */}

      {loading && (
        <section className={styles.state}>
          <div className={styles.loader} />

          <div>
            <strong>
              Preparing exploration engine
            </strong>

            <p>
              Loading verified dataset analysis...
            </p>
          </div>
        </section>
      )}

      {/* ERROR */}

      {!loading && error && (
        <section className={styles.error}>
          <strong>
            Exploration could not be loaded
          </strong>

          <p>{error}</p>
        </section>
      )}

      {/* CONTENT */}

      {!loading && !error && (
        <>
          {/* QUICK STATS */}

          <section className={styles.section}>
            <div className={styles.sectionHeading}>
              <div>
                <div className={styles.eyebrow}>
                  01 / DATA SNAPSHOT
                </div>

                <h2>
                  Start with
                  <br />
                  the structure.
                </h2>
              </div>

              <p>
                The exploration engine works from
                the verified analysis generated by
                AegisAI's backend.
              </p>
            </div>

            <div className={styles.snapshotGrid}>
              <div className={styles.snapshotCard}>
                <Table2 size={22} />

                <span>ROWS</span>

                <strong>
                  {formatNumber(rows)}
                </strong>
              </div>

              <div className={styles.snapshotCard}>
                <Layers3 size={22} />

                <span>COLUMNS</span>

                <strong>
                  {formatNumber(columns)}
                </strong>
              </div>

              <div className={styles.snapshotCard}>
                <TrendingUp size={22} />

                <span>NUMERIC</span>

                <strong>
                  {formatNumber(
                    numericColumns.length
                  )}
                </strong>
              </div>

              <div className={styles.snapshotCard}>
                <Database size={22} />

                <span>CATEGORICAL</span>

                <strong>
                  {formatNumber(
                    categoricalColumns.length
                  )}
                </strong>
              </div>

              <div className={styles.snapshotCard}>
                <FileSpreadsheet size={22} />

                <span>OTHER FIELDS</span>

                <strong>
                  {formatNumber(otherColumnsCount)}
                </strong>
              </div>
            </div>
          </section>

          {/* VIEW SWITCHER */}

          <section className={styles.section}>
            <div className={styles.sectionHeading}>
              <div>
                <div className={styles.eyebrow}>
                  02 / COLUMN EXPLORER
                </div>

                <h2>
                  Choose what
                  <br />
                  to investigate.
                </h2>
              </div>

              <div className={styles.viewSwitcher}>
                <button
                  className={
                    activeView === "numeric"
                      ? styles.activeButton
                      : ""
                  }
                  onClick={() =>
                    setActiveView("numeric")
                  }
                  disabled={
                    numericColumns.length === 0
                  }
                >
                  <Hash size={16} />
                  Numeric
                </button>

                <button
                  className={
                    activeView ===
                    "categorical"
                      ? styles.activeButton
                      : ""
                  }
                  onClick={() =>
                    setActiveView(
                      "categorical"
                    )
                  }
                  disabled={
                    usableCategoricalColumns.length ===
                    0
                  }
                >
                  <Database size={16} />
                  Categorical
                </button>
              </div>
            </div>

            {/* NUMERIC */}

            {activeView === "numeric" && (
              <div className={styles.explorer}>
                <div className={styles.selectorPanel}>
                  <label>
                    SELECT NUMERIC COLUMN
                  </label>

                  {numericColumns.length >
                  0 ? (
                    <select
                      value={selectedNumeric}
                      onChange={(event) =>
                        setSelectedNumeric(
                          event.target.value
                        )
                      }
                    >
                      {numericColumns.map(
                        (column: string) => (
                          <option
                            key={column}
                            value={column}
                          >
                            {column}
                          </option>
                        )
                      )}
                    </select>
                  ) : (
                    <div
                      className={
                        styles.emptySelector
                      }
                    >
                      No numeric columns available.
                    </div>
                  )}

                  {selectedNumericStats && (
                    <div
                      className={
                        styles.statsGrid
                      }
                    >
                      <div>
                        <span>COUNT</span>
                        <strong>
                          {formatNumber(
                            selectedNumericStats.count
                          )}
                        </strong>
                      </div>

                      <div>
                        <span>MEAN</span>
                        <strong>
                          {formatDecimal(
                            selectedNumericStats.mean
                          )}
                        </strong>
                      </div>

                      <div>
                        <span>MEDIAN</span>
                        <strong>
                          {formatDecimal(
                            selectedNumericStats.median
                          )}
                        </strong>
                      </div>

                      <div>
                        <span>STD DEV</span>
                        <strong>
                          {formatDecimal(
                            selectedNumericStats.std
                          )}
                        </strong>
                      </div>

                      <div>
                        <span>MIN</span>
                        <strong>
                          {formatDecimal(
                            selectedNumericStats.min
                          )}
                        </strong>
                      </div>

                      <div>
                        <span>MAX</span>
                        <strong>
                          {formatDecimal(
                            selectedNumericStats.max
                          )}
                        </strong>
                      </div>
                    </div>
                  )}
                </div>

                <div className={styles.chartPanel}>
                  <div className={styles.chartHeader}>
                    <div>
                      <span>
                        DISTRIBUTION
                      </span>

                      <h3>
                        {selectedNumeric ||
                          "Numeric column"}
                      </h3>
                    </div>

                    <BarChart3 size={22} />
                  </div>

                  {numericChartData.length >
                  0 ? (
                    <ResponsiveContainer
                      width="100%"
                      height={380}
                    >
                      <BarChart
                        data={numericChartData}
                      >
                        <CartesianGrid
                          strokeDasharray="3 3"
                          vertical={false}
                        />

                        <XAxis
                          dataKey="range"
                          tick={{
                            fontSize: 11,
                          }}
                        />

                        <YAxis
                          allowDecimals={false}
                          tick={{
                            fontSize: 11,
                          }}
                        />

                        <Tooltip />

                        <Bar
                          dataKey="count"
                          radius={[
                            6,
                            6,
                            0,
                            0,
                          ]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  ) : (
                    <div
                      className={
                        styles.chartEmpty
                      }
                    >
                      No distribution data is
                      available for this column.
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* CATEGORICAL */}

            {activeView ===
              "categorical" && (
              <div className={styles.explorer}>
                <div className={styles.selectorPanel}>
                  <label>
                    SELECT CATEGORICAL COLUMN
                  </label>

                  {usableCategoricalColumns.length >
                  0 ? (
                    <select
                      value={
                        selectedCategorical
                      }
                      onChange={(event) =>
                        setSelectedCategorical(
                          event.target.value
                        )
                      }
                    >
                      {usableCategoricalColumns.map(
                        (column: string) => (
                          <option
                            key={column}
                            value={column}
                          >
                            {column}
                          </option>
                        )
                      )}
                    </select>
                  ) : (
                    <div
                      className={
                        styles.emptySelector
                      }
                    >
                      No categorical columns
                      available.
                    </div>
                  )}

                  <div
                    className={
                      styles.categorySummary
                    }
                  >
                    <span>
                      TOP VALUES SHOWN
                    </span>

                    <strong>
                      {formatNumber(
                        selectedCategories.length
                      )}
                    </strong>
                  </div>
                </div>

                <div className={styles.chartPanel}>
                  <div className={styles.chartHeader}>
                    <div>
                      <span>
                        CATEGORY FREQUENCY
                      </span>

                      <h3>
                        {selectedCategorical ||
                          "Categorical column"}
                      </h3>
                    </div>

                    <Database size={22} />
                  </div>

                  {categoricalChartData.length >
                  0 ? (
                    <ResponsiveContainer
                      width="100%"
                      height={380}
                    >
                      <BarChart
                        data={
                          categoricalChartData
                        }
                        layout="vertical"
                        margin={{
                          left: 30,
                          right: 20,
                        }}
                      >
                        <CartesianGrid
                          strokeDasharray="3 3"
                          horizontal={false}
                        />

                        <XAxis
                          type="number"
                          allowDecimals={false}
                        />

                        <YAxis
                          type="category"
                          dataKey="value"
                          width={100}
                          tick={{
                            fontSize: 11,
                          }}
                        />

                        <Tooltip />

                        <Bar
                          dataKey="count"
                          radius={[
                            0,
                            6,
                            6,
                            0,
                          ]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  ) : (
                    <div
                      className={
                        styles.chartEmpty
                      }
                    >
                      No categorical data is
                      available.
                    </div>
                  )}
                </div>
              </div>
            )}
          </section>

          {/* CORRELATION */}

          <section className={styles.section}>
            <div className={styles.sectionHeading}>
              <div>
                <div className={styles.eyebrow}>
                  03 / RELATIONSHIPS
                </div>

                <h2>
                  What moves
                  <br />
                  together?
                </h2>
              </div>

              <p>
                Correlation measures the strength
                and direction of a linear relationship
                between numeric variables. It does not
                establish causation.
              </p>
            </div>

            <div className={styles.correlationCard}>
              <div className={styles.correlationTop}>
                <div>
                  <span>
                    CORRELATION PROFILE
                  </span>

                  <select
                    value={selectedNumeric}
                    onChange={(event) =>
                      setSelectedNumeric(
                        event.target.value
                      )
                    }
                  >
                    {numericColumns.map(
                      (column: string) => (
                        <option
                          key={column}
                          value={column}
                        >
                          {column}
                        </option>
                      )
                    )}
                  </select>

                  <p className={styles.correlationHint}>
                    Positive bars move together; negative bars
                    move in opposite directions.
                  </p>
                </div>

                <Sparkles size={22} />
              </div>

              {correlationData.length > 0 ? (
                <ResponsiveContainer
                  width="100%"
                  height={420}
                >
                  <BarChart
                    data={correlationData}
                    layout="vertical"
                    margin={{
                      top: 10,
                      right: 30,
                      left: 30,
                      bottom: 10,
                    }}
                  >
                    <CartesianGrid
                      strokeDasharray="3 3"
                      horizontal={false}
                    />

                    <XAxis
                      type="number"
                      domain={[-1, 1]}
                      tick={{
                        fontSize: 11,
                      }}
                    />

                    <YAxis
                      type="category"
                      dataKey="column"
                      width={130}
                      tick={{
                        fontSize: 11,
                      }}
                    />

                    <Tooltip
                      formatter={(value: any) => [
                        formatDecimal(value),
                        "Correlation",
                      ]}
                    />

                    <Bar
                      dataKey="correlation"
                      radius={[
                        0,
                        6,
                        6,
                        0,
                      ]}
                    >
                      {correlationData.map(
                        (item) => (
                          <Cell
                            key={item.column}
                            fill={
                              item.correlation >= 0
                                ? "#173b32"
                                : "#8b4a3c"
                            }
                          />
                        )
                      )}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              ) : (
                <div
                  className={styles.chartEmpty}
                >
                  Correlation analysis requires
                  numeric variables.
                </div>
              )}
            </div>
          </section>

          {/* FOOTER */}

          <footer className={styles.footer}>
            <div>
              <div className={styles.eyebrow}>
                AEGISAI / EXPLORE
              </div>

              <h2>
                Numbers first.
                <br />
                Intelligence second.
              </h2>
            </div>

            <a
              href={`/workspace?id=${datasetId}`}
              className={styles.backButton}
            >
              <ArrowLeft size={17} />
              Back to workspace
            </a>
          </footer>
        </>
      )}
    </main>
  );
}