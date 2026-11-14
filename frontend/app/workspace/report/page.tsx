"use client";

import {
  AlertTriangle,
  ArrowLeft,
  BarChart3,
  CheckCircle2,
  Download,
  FileBarChart2,
  FileText,
  ShieldCheck,
  Sparkles,
  Table2,
  TriangleAlert,
  TrendingUp,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { getAuthHeaders } from "@/lib/auth";
import styles from "./report.module.css";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type AnyObject = Record<string, any>;

type ReportData = {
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
    score: number;
    missing_values: number;
    duplicate_rows: number;
    constant_columns: string[];
    high_cardinality_columns: AnyObject[];
  };
  statistics: {
    numeric: AnyObject[];
    strongest_correlation?: {
      column1: string;
      column2: string;
      value: number;
    } | null;
  };
  anomalies: {
    available: boolean;
    count: number;
    normal_rows: number;
    percentage: number;
    message?: string | null;
  };
  executive_summary: string;
  summary_source: string;
  pdf_file?: string;
  download_url?: string;
};

function formatNumber(value: number | string | null | undefined) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "—";
  }

  return new Intl.NumberFormat("en-IN", {
    maximumFractionDigits: 2,
  }).format(Number(value));
}

function formatDate(value: string) {
  if (!value) return "—";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return value;
  }

  return date.toLocaleString("en-IN", {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

function humanizeColumn(value: string) {
  return value
    .replace(/_/g, " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

function sourceLabel(source: string) {
  if (source === "gemini") {
    return "Gemini explanation";
  }

  if (source === "local_verified_analysis") {
    return "Verified local analysis";
  }

  return source || "Verified analysis";
}

export default function ReportPage() {
  const [datasetId, setDatasetId] = useState<string | null>(null);
  const [report, setReport] = useState<ReportData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const id = params.get("id");

    setDatasetId(id);

    if (!id) {
      setLoading(false);
      setError("Dataset not selected.");
      return;
    }

    async function loadReport() {
      setLoading(true);
      setError("");

      try {
        const response = await fetch(
          `${API_BASE}/datasets/${id}/report`,
          {
            headers: getAuthHeaders(),
            cache: "no-store",
          }
        );

        const data = await response.json();

        if (!response.ok) {
          throw new Error(
            data?.detail || `Report request failed: ${response.status}`
          );
        }

        setReport(data);
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Unable to load the automated report."
        );
      } finally {
        setLoading(false);
      }
    }

    loadReport();
  }, []);

  const numericStats = useMemo(
    () => report?.statistics?.numeric ?? [],
    [report]
  );

  const highCardinality = useMemo(
    () => report?.quality?.high_cardinality_columns ?? [],
    [report]
  );

  const strongestCorrelation = report?.statistics?.strongest_correlation;

  async function downloadReport() {
    if (!datasetId) return;

    try {
      const response = await fetch(
        `${API_BASE}/datasets/${datasetId}/report/download`,
        {
          method: "GET",
          headers: getAuthHeaders(),
          cache: "no-store",
        }
      );

      if (!response.ok) {
        let message = `PDF download failed (${response.status}).`;

        try {
          const errorData = await response.json();
          message = errorData?.detail || message;
        } catch {
          // The server may return a non-JSON error response.
        }

        throw new Error(message);
      }

      const pdfBlob = await response.blob();
      const contentDisposition = response.headers.get("content-disposition");
      const encodedFilename = contentDisposition?.match(/filename\*=UTF-8''([^;]+)/i)?.[1];
      const plainFilename = contentDisposition?.match(/filename="?([^";]+)"?/i)?.[1];
      const filename = encodedFilename
        ? decodeURIComponent(encodedFilename)
        : plainFilename || `AegisAI_Report_${datasetId}.pdf`;

      const downloadUrl = window.URL.createObjectURL(pdfBlob);
      const link = document.createElement("a");
      link.href = downloadUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(downloadUrl);
    } catch (err) {
      window.alert(
        err instanceof Error ? err.message : "Unable to download the PDF report."
      );
    }
  }

  if (!datasetId || error) {
    return (
      <main className={styles.page}>
        <header className={styles.header}>
          <a href="/" className={styles.brand}>
            <div className={styles.brandMark}>A</div>
            <div>
              <strong>AegisAI</strong>
              <span>Report Studio</span>
            </div>
          </a>
        </header>

        <section className={styles.emptyState}>
          <div className={styles.emptyIcon}>
            <AlertTriangle size={26} />
          </div>
          <div className={styles.eyebrow}>REPORT STUDIO</div>
          <h1>Something needs attention.</h1>
          <p>{error || "Open Report Studio from a dataset workspace."}</p>
          <a href="/" className={styles.backButton}>
            <ArrowLeft size={16} />
            Back home
          </a>
        </section>
      </main>
    );
  }

  return (
    <main className={styles.page}>
      <header className={styles.header}>
        <a
          href={`/workspace?id=${datasetId}`}
          className={styles.brand}
        >
          <div className={styles.brandMark}>A</div>
          <div>
            <strong>AegisAI</strong>
            <span>Report Studio</span>
          </div>
        </a>

        <div className={styles.headerActions}>
          <div className={styles.headerStatus}>
            <span className={styles.statusDot} />
            VERIFIED REPORT
          </div>

          <button
            type="button"
            className={styles.downloadButton}
            onClick={downloadReport}
            disabled={!report}
          >
            <Download size={16} />
            Download PDF
          </button>
        </div>
      </header>

      {loading && (
        <section className={styles.loading}>
          <div className={styles.loadingOrb}>
            <Sparkles size={23} />
          </div>
          <div>
            <div className={styles.eyebrow}>REPORT ENGINE</div>
            <h2>Assembling your intelligence report.</h2>
            <p>
              Combining verified profile, quality, statistics and anomaly
              results...
            </p>
          </div>
        </section>
      )}

      {!loading && report && (
        <>
          <section className={styles.hero}>
            <div className={styles.heroCopy}>
              <div className={styles.eyebrow}>08 / AUTOMATED DATA REPORT</div>

              <h1>
                Your data,
                <br />
                <em>in one decision brief.</em>
              </h1>

              <p>
                AegisAI turns the computed evidence from your dataset into a
                structured intelligence report—then packages it as a
                professional PDF.
              </p>

              <div className={styles.heroMeta}>
                <span>
                  <FileText size={14} />
                  {report.dataset_name}
                </span>
                <span>
                  <Table2 size={14} />
                  Dataset #{report.dataset_id}
                </span>
                <span>
                  <CheckCircle2 size={14} />
                  Generated {formatDate(report.generated_at)}
                </span>
              </div>
            </div>

            <div className={styles.heroCard}>
              <div className={styles.heroCardTop}>
                <span>REPORT STATUS</span>
                <CheckCircle2 size={20} />
              </div>

              <strong>Analysis complete</strong>

              <div className={styles.heroCardSource}>
                <Sparkles size={15} />
                <span>{sourceLabel(report.summary_source)}</span>
              </div>

              <button
                type="button"
                onClick={downloadReport}
                className={styles.heroDownload}
              >
                <Download size={17} />
                Download complete PDF
              </button>
            </div>
          </section>

          <section className={styles.metrics}>
            <div className={styles.metric}>
              <span>ROWS</span>
              <strong>{formatNumber(report.overview.rows)}</strong>
              <small>Records analyzed</small>
            </div>

            <div className={styles.metric}>
              <span>COLUMNS</span>
              <strong>{formatNumber(report.overview.columns)}</strong>
              <small>Fields analyzed</small>
            </div>

            <div className={styles.metric}>
              <span>QUALITY SCORE</span>
              <strong>{formatNumber(report.quality.score)}</strong>
              <small>Out of 100</small>
            </div>

            <div className={styles.metric}>
              <span>ANOMALIES</span>
              <strong>{formatNumber(report.anomalies.count)}</strong>
              <small>{formatNumber(report.anomalies.percentage)}% of rows</small>
            </div>
          </section>

          <section className={styles.section}>
            <div className={styles.sectionIntro}>
              <div>
                <div className={styles.eyebrow}>01 / EXECUTIVE SUMMARY</div>
                <h2>What the report says.</h2>
              </div>

              <div className={styles.verifiedBadge}>
                <ShieldCheck size={15} />
                Grounded in computed evidence
              </div>
            </div>

            <div className={styles.summaryCard}>
              <div className={styles.summaryMark}>
                <Sparkles size={20} />
              </div>
              <div className={styles.summaryText}>
                {report.executive_summary
                  .split(/\n+/)
                  .filter(Boolean)
                  .map((paragraph, index) => (
                    <p key={`${paragraph}-${index}`}>{paragraph}</p>
                  ))}
              </div>
            </div>
          </section>

          <section className={styles.section}>
            <div className={styles.sectionIntro}>
              <div>
                <div className={styles.eyebrow}>02 / DATASET OVERVIEW</div>
                <h2>Know the shape of the data.</h2>
              </div>
              <p>
                The report separates structural facts from analytical
                interpretation so the evidence stays traceable.
              </p>
            </div>

            <div className={styles.twoColumn}>
              <div className={styles.panel}>
                <div className={styles.panelTitle}>
                  <Table2 size={18} />
                  Structure
                </div>

                <div className={styles.structureGrid}>
                  <div>
                    <span>NUMERIC FIELDS</span>
                    <strong>{report.overview.numeric_columns.length}</strong>
                  </div>
                  <div>
                    <span>CATEGORICAL FIELDS</span>
                    <strong>
                      {report.overview.categorical_columns.length}
                    </strong>
                  </div>
                </div>

                <div className={styles.chips}>
                  {report.overview.numeric_columns.map((column) => (
                    <span key={column}>{humanizeColumn(column)}</span>
                  ))}
                </div>
              </div>

              <div className={styles.panel}>
                <div className={styles.panelTitle}>
                  <ShieldCheck size={18} />
                  Quality signals
                </div>

                <div className={styles.qualityList}>
                  <div>
                    <span>Missing values</span>
                    <strong>{formatNumber(report.quality.missing_values)}</strong>
                  </div>
                  <div>
                    <span>Duplicate rows</span>
                    <strong>{formatNumber(report.quality.duplicate_rows)}</strong>
                  </div>
                  <div>
                    <span>Constant columns</span>
                    <strong>
                      {formatNumber(report.quality.constant_columns.length)}
                    </strong>
                  </div>
                  <div>
                    <span>High-cardinality columns</span>
                    <strong>{formatNumber(highCardinality.length)}</strong>
                  </div>
                </div>
              </div>
            </div>
          </section>

          <section className={styles.section}>
            <div className={styles.sectionIntro}>
              <div>
                <div className={styles.eyebrow}>03 / STATISTICAL FINDINGS</div>
                <h2>The numbers behind the story.</h2>
              </div>
              <p>
                Core descriptive statistics are pulled directly from the
                backend analysis engine.
              </p>
            </div>

            <div className={styles.statsTable}>
              <div className={styles.tableHeader}>
                <span>FIELD</span>
                <span>MEAN</span>
                <span>MEDIAN</span>
                <span>MIN</span>
                <span>MAX</span>
              </div>

              {numericStats.map((item) => (
                <div className={styles.tableRow} key={item.column}>
                  <strong>{humanizeColumn(String(item.column))}</strong>
                  <span>{formatNumber(item.mean)}</span>
                  <span>{formatNumber(item.median)}</span>
                  <span>{formatNumber(item.min)}</span>
                  <span>{formatNumber(item.max)}</span>
                </div>
              ))}
            </div>

            {strongestCorrelation && (
              <div className={styles.correlationCard}>
                <div className={styles.correlationIcon}>
                  <TrendingUp size={22} />
                </div>
                <div>
                  <span>STRONGEST OBSERVED CORRELATION</span>
                  <strong>
                    {humanizeColumn(strongestCorrelation.column1)}{" "}
                    <b>↔</b>{" "}
                    {humanizeColumn(strongestCorrelation.column2)}
                  </strong>
                </div>
                <div className={styles.correlationValue}>
                  {Number(strongestCorrelation.value).toFixed(4)}
                </div>
              </div>
            )}
          </section>

          <section className={styles.section}>
            <div className={styles.sectionIntro}>
              <div>
                <div className={styles.eyebrow}>04 / ANOMALY INTELLIGENCE</div>
                <h2>Records that deserve a closer look.</h2>
              </div>
              <p>
                Anomalies are model-flagged records, not automatic errors.
                AegisAI keeps that distinction explicit.
              </p>
            </div>

            <div className={styles.anomalyPanel}>
              <div className={styles.anomalyMain}>
                <div className={styles.anomalyIcon}>
                  <TriangleAlert size={22} />
                </div>
                <div>
                  <span>MODEL-FLAGGED RECORDS</span>
                  <strong>{formatNumber(report.anomalies.count)}</strong>
                  <p>
                    {formatNumber(report.anomalies.percentage)}% of the analyzed
                    dataset.
                  </p>
                </div>
              </div>

              <div className={styles.anomalyNormal}>
                <span>NORMAL ROWS</span>
                <strong>{formatNumber(report.anomalies.normal_rows)}</strong>
              </div>
            </div>
          </section>

          {highCardinality.length > 0 && (
            <section className={styles.section}>
              <div className={styles.sectionIntro}>
                <div>
                  <div className={styles.eyebrow}>05 / QUALITY ATTENTION</div>
                  <h2>Fields worth reviewing.</h2>
                </div>
                <p>
                  High-cardinality fields can require special handling during
                  analytics and machine-learning preparation.
                </p>
              </div>

              <div className={styles.attentionGrid}>
                {highCardinality.map((item) => (
                  <div className={styles.attentionCard} key={item.column}>
                    <div className={styles.attentionTop}>
                      <BarChart3 size={17} />
                      <span>{formatNumber(item.percentage)}%</span>
                    </div>
                    <strong>{humanizeColumn(String(item.column))}</strong>
                    <small>
                      {formatNumber(item.unique_values)} unique values
                    </small>
                  </div>
                ))}
              </div>
            </section>
          )}

          <section className={styles.finalCta}>
            <div>
              <div className={styles.eyebrow}>REPORT COMPLETE</div>
              <h2>Take the evidence with you.</h2>
              <p>
                Download the complete AegisAI intelligence report as a
                professional PDF.
              </p>
            </div>

            <button
              type="button"
              className={styles.finalDownload}
              onClick={downloadReport}
            >
              <Download size={18} />
              Download PDF
            </button>
          </section>

          <footer className={styles.footer}>
            <a href={`/workspace?id=${datasetId}`}>
              <ArrowLeft size={15} />
              Back to workspace
            </a>

            <span>
              AegisAI · Grounded Data Intelligence · Dataset #{datasetId}
            </span>
          </footer>
        </>
      )}
    </main>
  );
}
