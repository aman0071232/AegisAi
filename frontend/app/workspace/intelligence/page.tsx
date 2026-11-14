"use client";

import { useEffect, useMemo, useState } from "react";
import styles from "./intelligence.module.css";
import { getAuthHeaders } from "@/lib/auth";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type Finding = {
  type: string;
  title: string;
  value: string | number;
  unit: string;
  detail: string;
};

type IntelligenceResponse = {
  dataset_id: number;
  dataset_name: string;
  generated_at: string;
  overview: {
    rows: number;
    columns: number;
    numeric_columns: string[];
    categorical_columns: string[];
  };
  quality: {
    score: number | null;
    missing_values: number;
    duplicate_rows: number;
  };
  anomalies: {
    available: boolean;
    count: number;
    percentage: number;
    normal_rows: number;
  };
  anomaly_investigation: {
    severity_counts: Record<string, number>;
    top_records: Array<Record<string, unknown>>;
  };
  models: Array<{
    model_id: string;
    model_name: string;
    problem_type: string;
    target_column: string;
    metrics: Record<string, unknown>;
  }>;
  findings: Finding[];
  grounding: { source: string; llm_used_for_numbers: boolean; note: string };
};

function formatNumber(value: unknown) {
  if (typeof value !== "number" || !Number.isFinite(value))
    return String(value ?? "—");
  return new Intl.NumberFormat("en-IN", { maximumFractionDigits: 2 }).format(
    value,
  );
}

export default function IntelligencePage() {
  const [data, setData] = useState<IntelligenceResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [datasetId, setDatasetId] = useState<number | null>(null);

  useEffect(() => {
    const id = new URLSearchParams(window.location.search).get("id");
    setDatasetId(Number(id || 24));
  }, []);

  useEffect(() => {
    if (!datasetId) return;
    const load = async () => {
      try {
        setLoading(true);
        setError("");
        const response = await fetch(
          `${API_BASE}/datasets/${datasetId}/intelligence`,
          { cache: "no-store", headers: getAuthHeaders() },
        );
        const payload = await response.json();
        if (!response.ok)
          throw new Error(payload?.detail || "Unable to load intelligence.");
        setData(payload);
      } catch (err) {
        setError(
          err instanceof Error ? err.message : "Unable to load intelligence.",
        );
      } finally {
        setLoading(false);
      }
    };
    load();
  }, [datasetId]);

  const latestModel = useMemo(() => data?.models?.[0], [data]);

  if (loading) {
    return (
      <main className={styles.shell}>
        <div className={styles.loading}>
          Building cross-module intelligence…
        </div>
      </main>
    );
  }

  if (error) {
    return (
      <main className={styles.shell}>
        <div className={styles.error}>
          <span>INTELLIGENCE ERROR</span>
          <h1>{error}</h1>
          <p>Verify that the backend is running and the dataset exists.</p>
        </div>
      </main>
    );
  }

  if (!data) return null;

  return (
    <main className={styles.shell}>
      <header className={styles.hero}>
        <div>
          <div className={styles.eyebrow}>06 / CROSS-MODULE INTELLIGENCE</div>
          <h1>Aegis Intelligence.</h1>
          <p>
            One verified view across data quality, EDA, anomalies and machine
            learning.
          </p>
        </div>
        <div className={styles.datasetBadge}>{data.dataset_name}</div>
      </header>

      <section className={styles.metrics}>
        <article>
          <span>ROWS</span>
          <strong>{formatNumber(data.overview.rows)}</strong>
        </article>
        <article>
          <span>COLUMNS</span>
          <strong>{formatNumber(data.overview.columns)}</strong>
        </article>
        <article>
          <span>QUALITY</span>
          <strong>
            {data.quality.score == null
              ? "—"
              : `${formatNumber(data.quality.score)}`}
          </strong>
        </article>
        <article>
          <span>ANOMALIES</span>
          <strong>{formatNumber(data.anomalies.count)}</strong>
          <small>{formatNumber(data.anomalies.percentage)}% flagged</small>
        </article>
      </section>

      <section className={styles.grid}>
        <div className={styles.panel}>
          <div className={styles.panelLabel}>01 / EXECUTIVE SIGNALS</div>
          <h2>What the system knows.</h2>
          <div className={styles.findings}>
            {data.findings.map((finding, index) => (
              <div className={styles.finding} key={`${finding.title}-${index}`}>
                <div className={styles.findingTop}>
                  <span>{finding.type.toUpperCase()}</span>
                  <b>
                    {finding.value}
                    {finding.unit === "score"
                      ? "/100"
                      : finding.unit
                        ? ` ${finding.unit}`
                        : ""}
                  </b>
                </div>
                <h3>{finding.title}</h3>
                <p>{finding.detail}</p>
              </div>
            ))}
          </div>
        </div>

        <div className={styles.panelDark}>
          <div className={styles.panelLabel}>02 / RISK SIGNAL</div>
          <h2>Model-flagged anomalies.</h2>
          <div className={styles.bigNumber}>
            {formatNumber(data.anomalies.count)}
          </div>
          <p>
            {formatNumber(data.anomalies.percentage)}% of rows were flagged.
            These are investigation signals, not confirmed data errors.
          </p>
          <div className={styles.severityRow}>
            {Object.entries(
              data.anomaly_investigation.severity_counts || {},
            ).map(([key, value]) => (
              <span key={key}>
                <b>{formatNumber(value)}</b> {key}
              </span>
            ))}
          </div>
        </div>

        <div className={styles.panelWide}>
          <div className={styles.panelLabel}>03 / MODEL INTELLIGENCE</div>
          <div className={styles.modelHeader}>
            <div>
              <h2>Latest trained model.</h2>
              <p>
                {latestModel
                  ? `${latestModel.model_name} · ${latestModel.problem_type} · target: ${latestModel.target_column}`
                  : "No trained model history found."}
              </p>
            </div>
            <span className={styles.verified}>VERIFIED ARTIFACT</span>
          </div>
          {latestModel ? (
            <div className={styles.metricsRow}>
              {Object.entries(latestModel.metrics || {})
                .slice(0, 5)
                .map(([key, value]) => (
                  <div key={key}>
                    <span>{key.replaceAll("_", " ").toUpperCase()}</span>
                    <strong>
                      {typeof value === "number"
                        ? formatNumber(value)
                        : String(value)}
                    </strong>
                  </div>
                ))}
            </div>
          ) : (
            <div className={styles.empty}>
              Train a model in Model Lab to add ML evidence here.
            </div>
          )}
        </div>
      </section>

      <section className={styles.grounding}>
        <div className={styles.check}>✓</div>
        <div>
          <strong>Grounded intelligence</strong>
          <p>
            {data.grounding.note} The intelligence layer does not use an LLM to
            calculate numerical results.
          </p>
        </div>
        <div className={styles.source}>{data.grounding.source}</div>
      </section>
    </main>
  );
}
