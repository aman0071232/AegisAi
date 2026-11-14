"use client";

import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ChevronRight,
  CircleAlert,
  Database,
  Gauge,
  Layers3,
  ShieldAlert,
  Sparkles,
  Target,
} from "lucide-react";
import styles from "./anomalies.module.css";
import { getAuthHeaders } from "@/lib/auth";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type Driver = {
  feature: string;
  deviation: number;
  value: number | string | null;
  contribution_percentage: number;
};

type AnomalyRecord = {
  record_index: number;
  severity: "critical" | "high" | "moderate" | string;
  anomaly_score: number;
  isolation_strength: number;
  decision_score: number;
  top_drivers: Driver[];
  values: Record<string, unknown>;
};

type FeatureSummary = {
  feature: string;
  median: number;
  q1: number;
  q3: number;
  max_deviation: number;
  flagged_mean_deviation: number;
};

type InvestigationResponse = {
  dataset_id: number;
  dataset_name: string;
  available: boolean;
  method: string;
  n_estimators: number;
  contamination: string;
  random_state: number;
  total_rows: number;
  numeric_columns: string[];
  anomalies: number;
  normal_rows: number;
  anomaly_percentage: number;
  returned_records: number;
  severity_counts: Record<string, number>;
  feature_summary: FeatureSummary[];
  records: AnomalyRecord[];
  message?: string;
};

function formatNumber(value: number, digits = 0) {
  if (!Number.isFinite(value)) return "—";
  return value.toLocaleString("en-IN", {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  });
}

function formatFeature(feature: string) {
  return feature
    .replace(/_/g, " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

function formatValue(value: unknown) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") return formatNumber(value, Math.abs(value) < 10 ? 3 : 2);
  return String(value);
}

export default function AnomalyInvestigationPage() {
  const [datasetId, setDatasetId] = useState<string>("");
  const [data, setData] = useState<InvestigationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [severity, setSeverity] = useState("all");
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const id = params.get("id") || "";
    setDatasetId(id);

    if (!id) {
      setError("No dataset ID was provided.");
      setLoading(false);
      return;
    }

    const load = async () => {
      try {
        setLoading(true);
        setError("");

        const response = await fetch(
          `${API_BASE}/datasets/${id}/anomalies/investigation?limit=50&top_drivers=5`,
          {
            cache: "no-store",
            headers: getAuthHeaders(),
          }
        );

        const payload = await response.json();

        if (!response.ok) {
          throw new Error(
            payload?.detail || "Anomaly investigation could not be loaded."
          );
        }

        setData(payload);

        if (payload?.records?.length) {
          setSelectedIndex(payload.records[0].record_index);
        }
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Anomaly investigation could not be loaded."
        );
      } finally {
        setLoading(false);
      }
    };

    load();
  }, []);

  const filteredRecords = useMemo(() => {
    if (!data?.records) return [];

    if (severity === "all") return data.records;

    return data.records.filter(
      (record) => record.severity === severity
    );
  }, [data, severity]);

  const selectedRecord = useMemo(() => {
    if (!filteredRecords.length) return null;

    const exact = filteredRecords.find(
      (record) => record.record_index === selectedIndex
    );

    return exact || filteredRecords[0];
  }, [filteredRecords, selectedIndex]);

  const strongestFeature = data?.feature_summary?.[0];

  return (
    <main className={styles.page}>
      <header className={styles.topbar}>
        <a href={`/workspace?id=${datasetId}`} className={styles.backLink}>
          <ArrowLeft size={17} />
          Workspace
        </a>

        <div className={styles.brand}>
          <div className={styles.brandMark}>A</div>
          <div>
            <strong>AegisAI</strong>
            <span>Anomaly Investigation</span>
          </div>
        </div>

        <div className={styles.liveStatus}>
          <span />
          INVESTIGATION ONLINE
        </div>
      </header>

      <section className={styles.hero}>
        <div className={styles.heroCopy}>
          <div className={styles.eyebrow}>
            ADVANCED ANALYSIS / DATASET {datasetId || "—"}
          </div>

          <h1>
            Find the records
            <br />
            <span>that need attention.</span>
          </h1>

          <p>
            AegisAI goes beyond anomaly counts. It ranks unusual
            observations, estimates severity and identifies the numerical
            features that contributed most to each record being flagged.
          </p>
        </div>

        <div className={styles.heroPanel}>
          <div className={styles.heroPanelIcon}>
            <ShieldAlert size={27} />
          </div>

          <div>
            <span>DETECTION ENGINE</span>
            <strong>{data?.method || "Isolation Forest"}</strong>
            <small>
              {data ? `${data.n_estimators} estimators · random state ${data.random_state}` : "Loading engine metadata"}
            </small>
          </div>
        </div>
      </section>

      {loading && (
        <section className={styles.stateCard}>
          <Sparkles size={25} className={styles.spin} />
          <div>
            <strong>Investigating unusual records</strong>
            <span>Calculating anomaly strength, severity and feature drivers...</span>
          </div>
        </section>
      )}

      {!loading && error && (
        <section className={styles.errorCard}>
          <AlertTriangle size={25} />
          <div>
            <strong>Investigation could not be loaded</strong>
            <span>{error}</span>
          </div>
        </section>
      )}

      {!loading && !error && data?.available && (
        <>
          <section className={styles.section}>
            <div className={styles.sectionHeader}>
              <div>
                <span className={styles.eyebrow}>01 / SIGNAL OVERVIEW</span>
                <h2>How unusual is this dataset?</h2>
              </div>

              <p>
                Model flags are investigation signals, not confirmed data
                errors. Review the evidence before changing a record.
              </p>
            </div>

            <div className={styles.metrics}>
              <div className={styles.metric}>
                <div className={styles.metricIcon}><Target size={19} /></div>
                <span>ANOMALIES</span>
                <strong>{formatNumber(data.anomalies)}</strong>
                <small>{formatNumber(data.anomaly_percentage, 2)}% of rows</small>
              </div>

              <div className={styles.metric}>
                <div className={styles.metricIcon}><CircleAlert size={19} /></div>
                <span>CRITICAL</span>
                <strong>{formatNumber(data.severity_counts.critical || 0)}</strong>
                <small>highest investigation tier</small>
              </div>

              <div className={styles.metric}>
                <div className={styles.metricIcon}><Gauge size={19} /></div>
                <span>HIGH</span>
                <strong>{formatNumber(data.severity_counts.high || 0)}</strong>
                <small>strong anomaly signals</small>
              </div>

              <div className={styles.metric}>
                <div className={styles.metricIcon}><Database size={19} /></div>
                <span>REVIEW QUEUE</span>
                <strong>{formatNumber(data.returned_records)}</strong>
                <small>records loaded for investigation</small>
              </div>
            </div>
          </section>

          <section className={styles.section}>
            <div className={styles.sectionHeader}>
              <div>
                <span className={styles.eyebrow}>02 / FEATURE SIGNALS</span>
                <h2>What is driving the unusualness?</h2>
              </div>

              <p>
                Robust deviation compares flagged records with the normal
                distribution of each numerical feature.
              </p>
            </div>

            <div className={styles.featureGrid}>
              {data.feature_summary.slice(0, 6).map((feature) => {
                const width = Math.min(
                  100,
                  Math.max(8, feature.flagged_mean_deviation * 20)
                );

                return (
                  <div className={styles.featureCard} key={feature.feature}>
                    <div className={styles.featureTop}>
                      <span>{formatFeature(feature.feature)}</span>
                      <strong>
                        {formatNumber(feature.flagged_mean_deviation, 2)}×
                      </strong>
                    </div>

                    <div className={styles.featureBar}>
                      <span style={{ width: `${width}%` }} />
                    </div>

                    <div className={styles.featureMeta}>
                      <span>Median {formatNumber(feature.median, 3)}</span>
                      <span>Max deviation {formatNumber(feature.max_deviation, 2)}×</span>
                    </div>
                  </div>
                );
              })}
            </div>

            {strongestFeature && (
              <div className={styles.signalNote}>
                <Layers3 size={20} />
                <span>
                  The strongest aggregate signal in the returned feature
                  summary is <b>{formatFeature(strongestFeature.feature)}</b>,
                  with a maximum deviation of{" "}
                  <b>{formatNumber(strongestFeature.max_deviation, 2)}×</b>.
                </span>
              </div>
            )}
          </section>

          <section className={styles.section}>
            <div className={styles.sectionHeader}>
              <div>
                <span className={styles.eyebrow}>03 / INVESTIGATION QUEUE</span>
                <h2>Review flagged records.</h2>
              </div>

              <div className={styles.filters}>
                {["all", "critical", "high", "moderate"].map((value) => (
                  <button
                    key={value}
                    className={severity === value ? styles.filterActive : ""}
                    onClick={() => setSeverity(value)}
                  >
                    {value}
                  </button>
                ))}
              </div>
            </div>

            <div className={styles.investigationGrid}>
              <div className={styles.recordList}>
                {filteredRecords.map((record) => (
                  <button
                    key={record.record_index}
                    className={`${styles.recordItem} ${
                      selectedRecord?.record_index === record.record_index
                        ? styles.recordSelected
                        : ""
                    }`}
                    onClick={() => setSelectedIndex(record.record_index)}
                  >
                    <div className={styles.recordRank}>
                      {String(record.record_index).padStart(3, "0")}
                    </div>

                    <div className={styles.recordMain}>
                      <div className={styles.recordTitle}>
                        <span className={`${styles.severity} ${styles[record.severity] || ""}`}>
                          {record.severity}
                        </span>
                        <strong>
                          anomaly {formatNumber(record.anomaly_score, 2)}
                        </strong>
                      </div>

                      <span className={styles.recordDriver}>
                        {record.top_drivers?.[0]
                          ? `${formatFeature(record.top_drivers[0].feature)} · ${formatNumber(
                              record.top_drivers[0].contribution_percentage,
                              1
                            )}% contribution`
                          : "Driver information unavailable"}
                      </span>
                    </div>

                    <ChevronRight size={18} />
                  </button>
                ))}
              </div>

              <div className={styles.detailPanel}>
                {selectedRecord ? (
                  <>
                    <div className={styles.detailHeader}>
                      <div>
                        <span className={styles.eyebrow}>SELECTED RECORD</span>
                        <h3>
                          #{selectedRecord.record_index}
                          <span className={`${styles.severity} ${styles[selectedRecord.severity] || ""}`}>
                            {selectedRecord.severity}
                          </span>
                        </h3>
                      </div>

                      <div className={styles.score}>
                        <span>ANOMALY SCORE</span>
                        <strong>{formatNumber(selectedRecord.anomaly_score, 2)}</strong>
                      </div>
                    </div>

                    <div className={styles.driverSection}>
                      <div className={styles.detailLabel}>
                        TOP CONTRIBUTING SIGNALS
                      </div>

                      {selectedRecord.top_drivers.map((driver) => (
                        <div className={styles.driver} key={driver.feature}>
                          <div className={styles.driverHeading}>
                            <strong>{formatFeature(driver.feature)}</strong>
                            <span>{formatNumber(driver.contribution_percentage, 1)}%</span>
                          </div>

                          <div className={styles.driverBar}>
                            <span
                              style={{
                                width: `${Math.min(
                                  100,
                                  Math.max(3, driver.contribution_percentage)
                                )}%`,
                              }}
                            />
                          </div>

                          <div className={styles.driverMeta}>
                            <span>Value {formatValue(driver.value)}</span>
                            <span>
                              Deviation {formatNumber(driver.deviation, 2)}×
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>

                    <div className={styles.rowSection}>
                      <div className={styles.detailLabel}>RECORD EVIDENCE</div>

                      <div className={styles.rowGrid}>
                        {Object.entries(selectedRecord.values).map(
                          ([key, value]) => (
                            <div className={styles.rowCell} key={key}>
                              <span>{formatFeature(key)}</span>
                              <strong>{formatValue(value)}</strong>
                            </div>
                          )
                        )}
                      </div>
                    </div>

                    <div className={styles.caution}>
                      <AlertTriangle size={17} />
                      <span>
                        This record was flagged by the anomaly model. A high
                        score indicates unusual numerical behavior, but does
                        not by itself prove the record is incorrect.
                      </span>
                    </div>
                  </>
                ) : (
                  <div className={styles.emptyDetail}>
                    <ShieldAlert size={30} />
                    <span>Select a flagged record to inspect its evidence.</span>
                  </div>
                )}
              </div>
            </div>
          </section>

          <footer className={styles.footer}>
            <div>
              <strong>AegisAI</strong>
              <span>Verified anomaly intelligence</span>
            </div>
            <a href={`/workspace?id=${datasetId}`}>
              Back to workspace <ArrowLeft size={16} />
            </a>
          </footer>
        </>
      )}
    </main>
  );
}
