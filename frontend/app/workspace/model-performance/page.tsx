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

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000";

type MetricValue = number | string | null | undefined;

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

    error_records: Array<{
      test_position: number;
      record_index: string | number | null;
      actual: number;
      predicted: number;
      error: number;
      absolute_error: number;
      direction: string;
    }>;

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

function buildLinePath(
  points: Array<{
    actual: number;
    predicted: number;
  }>,
  width: number,
  height: number,
  padding: number
) {
  if (!points.length) {
    return "";
  }

  const allValues = points.flatMap((point) => [
    point.actual,
    point.predicted,
  ]);

  const min = Math.min(...allValues);
  const max = Math.max(...allValues);
  const range = max - min || 1;

  return points
    .map((point, index) => {
      const x =
        padding +
        (index / Math.max(points.length - 1, 1)) *
          (width - padding * 2);

      const y =
        height -
        padding -
        ((point.predicted - min) / range) *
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

      setResult(
        data as PerformanceResponse
      );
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

  const chartPoints = useMemo(
    () =>
      result?.prediction_analysis
        .actual_vs_predicted?.slice(
          0,
          100
        ) || [],
    [result]
  );

  const chartPath = useMemo(
    () =>
      buildLinePath(
        chartPoints,
        900,
        330,
        30
      ),
    [chartPoints]
  );

  const topErrors = useMemo(
    () =>
      [
        ...(result?.prediction_analysis
          .error_records || []),
      ]
        .sort(
          (a, b) =>
            Math.abs(b.absolute_error) -
            Math.abs(a.absolute_error)
        )
        .slice(0, 8),
    [result]
  );

  const maxImportance = useMemo(
    () =>
      Math.max(
        ...(result?.feature_importance ||
          []).map(
            (item) => item.importance
          ),
        1
      ),
    [result]
  );

  const maxDistribution = useMemo(
    () =>
      Math.max(
        ...(
          result?.prediction_analysis
            .prediction_distribution || []
        ).map(
          (item) => item.count
        ),
        1
      ),
    [result]
  );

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
          <Activity size={30} />
        </div>

        <p>
          Loading Model Performance
          Lab...
        </p>

        <span>
          Reconstructing the verified
          evaluation set.
        </span>
      </main>
    );
  }

  if (!result) {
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
          <TriangleAlert size={28} />

          <span>
            PERFORMANCE LAB
          </span>

          <h1>
            Unable to open model
            performance.
          </h1>

          <p>{error}</p>

          {datasetId && (
            <button
              className={
                styles.retryButton
              }
              onClick={() =>
                loadPerformance(
                  datasetId,
                  true
                )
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
    result.prediction_analysis
      .residual_summary;

  return (
    <main
      className={styles.page}
    >
      <div
        className={
          styles.backgroundGlow
        }
      />

      <div
        className={styles.shell}
      >
        <header
          className={styles.topbar}
        >
          <button
            className={
              styles.backButton
            }
            onClick={() =>
              window.history.length >
              1
                ? window.history.back()
                : window.location.assign(
                    `/workspace/model-governance?id=${result.dataset_id}`
                  )
            }
          >
            <ArrowLeft size={16} />
            Back
          </button>

          <div
            className={
              styles.topbarRight
            }
          >
            <div
              className={
                styles.statusBadge
              }
            >
              <span />
              Evaluation available
            </div>

            <button
              className={
                styles.refreshButton
              }
              onClick={() =>
                loadPerformance(
                  result.dataset_id,
                  true
                )
              }
              disabled={refreshing}
              aria-label="Refresh performance"
            >
              <RefreshCw
                size={16}
                className={
                  refreshing
                    ? styles.spin
                    : undefined
                }
              />
            </button>
          </div>
        </header>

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
              <span>
                MODEL INTELLIGENCE
              </span>

              <i />

              <span>
                04 / PERFORMANCE LAB
              </span>
            </div>

            <h1>
              Measure what the
              <br />
              model{" "}
              <em>
                actually learned.
              </em>
            </h1>

            <p>
              AegisAI evaluates the saved
              model against a deterministic
              held-out test split, turning
              predictions into transparent
              performance, error, and
              residual intelligence.
            </p>
          </div>

          <div
            className={
              styles.heroPanel
            }
          >
            <div
              className={
                styles.heroIcon
              }
            >
              <Gauge size={24} />
            </div>

            <div>
              <span>
                ACTIVE MODEL
              </span>

              <strong>
                {result.model.model_name}
              </strong>

              <small>
                {result.model.problem_type}
                {" · "}
                target{" "}
                <b>
                  {
                    result.model
                      .target_column
                  }
                </b>
              </small>
            </div>
          </div>
        </section>

        {error && (
          <div
            className={
              styles.errorBanner
            }
          >
            <TriangleAlert
              size={17}
            />

            {error}
          </div>
        )}

        <section
          className={
            styles.datasetStrip
          }
        >
          <div
            className={
              styles.datasetIdentity
            }
          >
            <div
              className={
                styles.smallIcon
              }
            >
              <Database size={17} />
            </div>

            <div>
              <span>
                DATASET
              </span>

              <strong>
                {result.dataset_name}
              </strong>
            </div>
          </div>

          <div
            className={
              styles.stripStats
            }
          >
            <div>
              <span>
                TRAIN
              </span>

              <strong>
                {result.evaluation.training_rows.toLocaleString()}
              </strong>
            </div>

            <div>
              <span>
                TEST
              </span>

              <strong>
                {result.evaluation.testing_rows.toLocaleString()}
              </strong>
            </div>

            <div>
              <span>
                SEED
              </span>

              <strong>
                {
                  result.evaluation
                    .random_state
                }
              </strong>
            </div>

            <div>
              <span>
                TRAINED
              </span>

              <strong>
                {formatDate(
                  result.model.trained_at
                )}
              </strong>
            </div>
          </div>
        </section>

        <section
          className={
            styles.section
          }
        >
          <div
            className={
              styles.sectionHeading
            }
          >
            <div>
              <span
                className={
                  styles.sectionEyebrow
                }
              >
                01 / VERIFIED METRICS
              </span>

              <h2>
                Performance at a
                glance.
              </h2>
            </div>

            <div
              className={
                styles.verified
              }
            >
              <ShieldCheck
                size={17}
              />

              Saved model · no
              retraining
            </div>
          </div>

          <div
            className={
              styles.metricGrid
            }
          >
            <article
              className={
                styles.metricCard
              }
            >
              <div
                className={
                  styles.metricTop
                }
              >
                <span>
                  R² SCORE
                </span>

                <Target size={17} />
              </div>

              <strong>
                {formatNumber(
                  metrics.r2_score,
                  4
                )}
              </strong>

              <p>
                Variance explained by the
                regression model on the
                reconstructed test set.
              </p>
            </article>

            <article
              className={
                styles.metricCard
              }
            >
              <div
                className={
                  styles.metricTop
                }
              >
                <span>
                  MAE
                </span>

                <Activity size={17} />
              </div>

              <strong>
                {formatNumber(
                  metrics.mae,
                  2
                )}
              </strong>

              <p>
                Average absolute
                difference between actual
                and predicted values.
              </p>
            </article>

            <article
              className={
                styles.metricCard
              }
            >
              <div
                className={
                  styles.metricTop
                }
              >
                <span>
                  RMSE
                </span>

                <BarChart3
                  size={17}
                />
              </div>

              <strong>
                {formatNumber(
                  metrics.rmse,
                  2
                )}
              </strong>

              <p>
                Error measure that gives
                larger mistakes more weight.
              </p>
            </article>
          </div>
        </section>

        <section
          className={
            styles.section
          }
        >
          <div
            className={
              styles.sectionHeading
            }
          >
            <div>
              <span
                className={
                  styles.sectionEyebrow
                }
              >
                02 / PREDICTION
                BEHAVIOUR
              </span>

              <h2>
                Actual versus
                predicted.
              </h2>
            </div>

            <span
              className={
                styles.sectionMeta
              }
            >
              {chartPoints.length}{" "}
              plotted test records
            </span>
          </div>

          <div
            className={
              styles.chartCard
            }
          >
            <div
              className={
                styles.chartLegend
              }
            >
              <span>
                <i
                  className={
                    styles.predictedDot
                  }
                />
                Predicted
              </span>

              <span>
                <i
                  className={
                    styles.actualDot
                  }
                />
                Actual reference
              </span>
            </div>

            <div
              className={
                styles.lineChart
              }
            >
              <div
                className={
                  styles.gridLines
                }
              >
                <i />
                <i />
                <i />
                <i />
                <i />
              </div>

              <svg
                viewBox="0 0 900 330"
                preserveAspectRatio="none"
                role="img"
                aria-label="Predicted values across test records"
              >
                <path
                  d={chartPath}
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="3"
                  vectorEffect="non-scaling-stroke"
                />
              </svg>
            </div>

            <div
              className={
                styles.chartFoot
              }
            >
              <span>
                Test-set sequence · first
                100 records
              </span>

              <span>
                Actual values are preserved
                in the detailed error table
                below.
              </span>
            </div>
          </div>
        </section>

        <section
          className={
            styles.twoColumn
          }
        >
          <div
            className={
              styles.section
            }
          >
            <div
              className={
                styles.sectionHeading
              }
            >
              <div>
                <span
                  className={
                    styles.sectionEyebrow
                  }
                >
                  03 / DISTRIBUTION
                </span>

                <h2>
                  Prediction spread.
                </h2>
              </div>
            </div>

            <div
              className={
                styles.distributionCard
              }
            >
              {(
                result
                  .prediction_analysis
                  .prediction_distribution ||
                []
              ).map(
                (
                  item,
                  index
                ) => (
                  <div
                    className={
                      styles.distributionRow
                    }
                    key={`${item.bin_start}-${index}`}
                  >
                    <span>
                      {item.bin_start !==
                      undefined
                        ? `${formatNumber(
                            item.bin_start,
                            0
                          )}–${formatNumber(
                            item.bin_end,
                            0
                          )}`
                        : "Range"}
                    </span>

                    <div
                      className={
                        styles.barTrack
                      }
                    >
                      <div
                        className={
                          styles.barFill
                        }
                        style={{
                          width: `${
                            (item.count /
                              maxDistribution) *
                            100
                          }%`,
                        }}
                      />
                    </div>

                    <strong>
                      {item.count}
                    </strong>
                  </div>
                )
              )}
            </div>
          </div>

          <div
            className={
              styles.section
            }
          >
            <div
              className={
                styles.sectionHeading
              }
            >
              <div>
                <span
                  className={
                    styles.sectionEyebrow
                  }
                >
                  04 / RESIDUALS
                </span>

                <h2>
                  Error behaviour.
                </h2>
              </div>
            </div>

            <div
              className={
                styles.residualCard
              }
            >
              <div>
                <span>
                  MEAN ERROR
                </span>

                <strong>
                  {formatNumber(
                    residual?.mean_error ??
                      null,
                    2
                  )}
                </strong>
              </div>

              <div>
                <span>
                  MEDIAN ERROR
                </span>

                <strong>
                  {formatNumber(
                    residual?.median_error ??
                      null,
                    2
                  )}
                </strong>
              </div>

              <div>
                <span>
                  MIN ERROR
                </span>

                <strong>
                  {formatNumber(
                    residual?.minimum_error ??
                      null,
                    2
                  )}
                </strong>
              </div>

              <div>
                <span>
                  MAX ERROR
                </span>

                <strong>
                  {formatNumber(
                    residual?.maximum_error ??
                      null,
                    2
                  )}
                </strong>
              </div>
            </div>
          </div>
        </section>

        <section
          className={
            styles.section
          }
        >
          <div
            className={
              styles.sectionHeading
            }
          >
            <div>
              <span
                className={
                  styles.sectionEyebrow
                }
              >
                05 / ERROR ANALYSIS
              </span>

              <h2>
                Where did the model
                miss?
              </h2>
            </div>

            <span
              className={
                styles.sectionMeta
              }
            >
              Largest absolute errors
            </span>
          </div>

          <div
            className={
              styles.tableCard
            }
          >
            <div
              className={
                styles.tableHead
              }
            >
              <span>
                RECORD
              </span>

              <span>
                ACTUAL
              </span>

              <span>
                PREDICTED
              </span>

              <span>
                ERROR
              </span>

              <span>
                DIRECTION
              </span>
            </div>

            {topErrors.map(
              (item) => (
                <div
                  className={
                    styles.tableRow
                  }
                  key={`${item.test_position}-${item.record_index}`}
                >
                  <strong>
                    #
                    {String(
                      item.record_index
                    )}
                  </strong>

                  <span>
                    {formatNumber(
                      item.actual,
                      2
                    )}
                  </span>

                  <span>
                    {formatNumber(
                      item.predicted,
                      2
                    )}
                  </span>

                  <span>
                    {formatNumber(
                      item.error,
                      2
                    )}
                  </span>

                  <span
                    className={
                      item.direction ===
                      "over_prediction"
                        ? styles.over
                        : item.direction ===
                          "under_prediction"
                        ? styles.under
                        : styles.exact
                    }
                  >
                    {item.direction.replace(
                      "_",
                      " "
                    )}
                  </span>
                </div>
              )
            )}

            {!topErrors.length && (
              <div
                className={
                  styles.emptyTable
                }
              >
                No error records were
                returned.
              </div>
            )}
          </div>
        </section>

        <section
          className={
            styles.section
          }
        >
          <div
            className={
              styles.sectionHeading
            }
          >
            <div>
              <span
                className={
                  styles.sectionEyebrow
                }
              >
                06 / MODEL DRIVERS
              </span>

              <h2>
                What enters the model?
              </h2>
            </div>

            <span
              className={
                styles.sectionMeta
              }
            >
              {
                result.features
                  .usable_features.length
              }{" "}
              usable features
            </span>
          </div>

          <div
            className={
              styles.featureCard
            }
          >
            {result.feature_importance
              .length > 0 ? (
              result.feature_importance
                .slice(0, 10)
                .map(
                  (
                    item,
                    index
                  ) => (
                    <div
                      className={
                        styles.featureRow
                      }
                      key={
                        item.feature
                      }
                    >
                      <div
                        className={
                          styles.featureName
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
                          {
                            item.feature
                          }
                        </strong>
                      </div>

                      <div
                        className={
                          styles.featureTrack
                        }
                      >
                        <div
                          className={
                            styles.featureFill
                          }
                          style={{
                            width: `${
                              (item.importance /
                                maxImportance) *
                              100
                            }%`,
                          }}
                        />
                      </div>

                      <b>
                        {formatNumber(
                          item.importance,
                          4
                        )}
                      </b>
                    </div>
                  )
                )
            ) : (
              <div
                className={
                  styles.noImportance
                }
              >
                <LineChart
                  size={22}
                />

                <div>
                  <strong>
                    Native feature
                    importance
                    unavailable
                  </strong>

                  <p>
                    This saved model does
                    not expose native
                    importance values. SHAP
                    remains the appropriate
                    next layer for local
                    explanation.
                  </p>
                </div>
              </div>
            )}
          </div>
        </section>

        <section
          className={
            styles.methodCard
          }
        >
          <div
            className={
              styles.methodIcon
            }
          >
            <CheckCircle2
              size={22}
            />
          </div>

          <div>
            <span>
              HOW THIS WAS VERIFIED
            </span>

            <h2>
              Deterministic evaluation,
              not a synthetic score.
            </h2>

            <p>
              AegisAI loaded the saved model
              artifact without retraining it
              and reproduced the test split
              using random state{" "}
              {
                result.evaluation
                  .random_state
              }
              . The metrics shown above
              come from those actual
              predictions.
            </p>
          </div>

          <div
            className={
              styles.methodTag
            }
          >
            <ShieldCheck
              size={15}
            />

            Grounded
          </div>
        </section>

        <footer
          className={styles.footer}
        >
          <span>
            AegisAI · Autonomous Data
            Intelligence
          </span>

          <span>
            Model Performance · Verified
            Test Metrics · Explainable ML
          </span>
        </footer>
      </div>
    </main>
  );
}