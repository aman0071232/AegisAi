"use client";

import {
  ArrowLeft,
  Check,
  Download,
  Eraser,
  FileDown,
  RefreshCw,
  ShieldCheck,
  Trash2,
  WandSparkles,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import styles from "./clean.module.css";
import { getAuthHeaders } from "@/lib/auth";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type ColumnInfo = {
  name: string;
  type: "numeric" | "categorical" | "date" | "other";
  missing: number;
};

type PreviewResponse = {
  dataset_id: number;
  summary: {
    before: {
      rows: number;
      columns: number;
      missing_values: number;
      duplicate_rows: number;
      numeric_outliers: Record<string, number>;
    };
    after: {
      rows: number;
      columns: number;
      missing_values: number;
      duplicate_rows: number;
      numeric_outliers: Record<string, number>;
    };
    rows_removed: number;
    columns_removed: number;
    changes: Array<Record<string, unknown>>;
  };
  columns: string[];
  preview: Array<Record<string, unknown>>;
};

type DatasetInfo = {
  profile: {
    rows?: number;
    columns?: number;
    column_details?: Array<{
      name?: string;
      type?: string;
      missing?: number;
      missing_values?: number;
    }>;
  };
  quality: {
    total_missing_values?: number;
    duplicate_rows?: number;
    numeric_outliers?: Record<string, number>;
  };
};

const missingStrategies = [
  { value: "mode", label: "Mode", description: "Best for categorical fields" },
  { value: "median", label: "Median", description: "Robust for numeric fields" },
  { value: "mean", label: "Mean", description: "Average numeric value" },
  { value: "drop_rows", label: "Drop rows", description: "Remove rows with missing values" },
  { value: "forward_fill", label: "Forward fill", description: "Use previous known value" },
  { value: "backward_fill", label: "Backward fill", description: "Use next known value" },
];

export default function CleanPage() {
  const [datasetId, setDatasetId] = useState<string | null>(null);
  const [dataset, setDataset] = useState<DatasetInfo | null>(null);
  const [missingStrategiesByColumn, setMissingStrategiesByColumn] =
    useState<Record<string, string>>({});
  const [outlierStrategies, setOutlierStrategies] = useState<
    Record<string, string>
  >({});
  const [removeDuplicates, setRemoveDuplicates] = useState(true);
  const [dropColumns, setDropColumns] = useState<string[]>([]);
  const [preview, setPreview] = useState<PreviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [applyLoading, setApplyLoading] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");
  const [cleanedDownloadUrl, setCleanedDownloadUrl] = useState<string | null>(null);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    setDatasetId(params.get("id"));
  }, []);

  useEffect(() => {
    if (!datasetId) return;

    async function load() {
      setLoading(true);
      setError("");

      try {
        const [profileResponse, qualityResponse] = await Promise.all([
          fetch(`${API_BASE}/datasets/${datasetId}/profile`, {
            headers: getAuthHeaders(),
          }),
          fetch(`${API_BASE}/datasets/${datasetId}/quality`, {
            headers: getAuthHeaders(),
          }),
        ]);

        const profile = await profileResponse.json();
        const quality = await qualityResponse.json();

        if (!profileResponse.ok || !qualityResponse.ok) {
          throw new Error(
            profile?.detail ||
              quality?.detail ||
              "Unable to load dataset quality information."
          );
        }

        setDataset({
          profile,
          quality,
        });
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Unable to load the dataset."
        );
      } finally {
        setLoading(false);
      }
    }

    load();
  }, [datasetId]);

  const columns = useMemo<ColumnInfo[]>(() => {
    const details = dataset?.profile?.column_details || [];

    return details.map((item) => {
      const type = String(item.type || "").toLowerCase();

      let normalized: ColumnInfo["type"] = "other";

      if (
        type.includes("int") ||
        type.includes("float") ||
        type.includes("number")
      ) {
        normalized = "numeric";
      } else if (
        type.includes("object") ||
        type.includes("string") ||
        type.includes("category")
      ) {
        normalized = "categorical";
      } else if (type.includes("date") || type.includes("time")) {
        normalized = "date";
      }

      return {
        name: String(item.name || ""),
        type: normalized,
        missing: Number(
          item.missing ?? item.missing_values ?? 0
        ),
      };
    });
  }, [dataset]);

  const missingColumns = useMemo(
    () => columns.filter((column) => column.missing > 0),
    [columns]
  );

  const numericOutliers = dataset?.quality?.numeric_outliers || {};

  const outlierColumns = useMemo(
    () =>
      Object.entries(numericOutliers).filter(
        ([, count]) => Number(count) > 0
      ),
    [numericOutliers]
  );

  async function runPreview() {
    if (!datasetId) return;

    setPreviewLoading(true);
    setError("");
    setSuccess("");

    try {
      const response = await fetch(
        `${API_BASE}/datasets/${datasetId}/clean/preview`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            ...getAuthHeaders(),
          },
          body: JSON.stringify({
            missing_values: missingStrategiesByColumn,
            remove_duplicates: removeDuplicates,
            outliers: outlierStrategies,
            drop_columns: dropColumns,
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data?.detail || "Cleaning preview failed."
        );
      }

      setPreview(data);
      setSuccess("Preview generated. Nothing has been changed yet.");
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to generate cleaning preview."
      );
    } finally {
      setPreviewLoading(false);
    }
  }

  async function downloadCleanedFile(downloadPath: string, fallbackName: string) {
    const fileUrl = downloadPath.startsWith("http")
      ? downloadPath
      : `${API_BASE}${downloadPath.startsWith("/") ? "" : "/"}${downloadPath}`;

    const response = await fetch(fileUrl, {
      method: "GET",
      headers: getAuthHeaders(),
      cache: "no-store",
    });

    if (!response.ok) {
      let message = `Download failed (${response.status}).`;
      try {
        const errorData = await response.json();
        message = errorData?.detail || message;
      } catch {
        // The server may return a non-JSON error response.
      }
      throw new Error(message);
    }

    const blob = await response.blob();
    const disposition = response.headers.get("content-disposition");
    const encodedName = disposition?.match(/filename\*=UTF-8''([^;]+)/i)?.[1];
    const plainName = disposition?.match(/filename="?([^";]+)"?/i)?.[1];
    const fileName = encodedName
      ? decodeURIComponent(encodedName)
      : plainName || fallbackName;

    const objectUrl = window.URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = fileName;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => window.URL.revokeObjectURL(objectUrl), 1000);
  }

  async function applyCleaning() {
    if (!datasetId) return;

    setApplyLoading(true);
    setError("");
    setSuccess("");

    try {
      const response = await fetch(
        `${API_BASE}/datasets/${datasetId}/clean/apply`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            ...getAuthHeaders(),
          },
          body: JSON.stringify({
            missing_values: missingStrategiesByColumn,
            remove_duplicates: removeDuplicates,
            outliers: outlierStrategies,
            drop_columns: dropColumns,
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data?.detail || "Unable to apply cleaning."
        );
      }

      setSuccess(
        `Clean dataset created: ${data?.file_name || "cleaned dataset"}`
      );

      setPreview((current) =>
        current
          ? {
              ...current,
              summary: data.summary,
            }
          : current
      );

      if (data.download_url) {
        setCleanedDownloadUrl(data.download_url);
        await downloadCleanedFile(
          data.download_url,
          data.file_name || `AegisAI_Cleaned_${datasetId}.xlsx`
        );
      } else {
        throw new Error("Cleaning completed, but the server did not return a download link.");
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to apply cleaning."
      );
    } finally {
      setApplyLoading(false);
    }
  }

  function toggleDropColumn(column: string) {
    setDropColumns((current) =>
      current.includes(column)
        ? current.filter((item) => item !== column)
        : [...current, column]
    );
  }

  if (!datasetId) {
    return (
      <main className={styles.page}>
        <section className={styles.emptyState}>
          <Eraser size={28} />
          <h1>Dataset not selected</h1>
          <p>Open Cleaning Studio from a dataset workspace.</p>
          <a href="/" className={styles.backButton}>
            <ArrowLeft size={16} />
            Back home
          </a>
        </section>
      </main>
    );
  }

  const before = preview?.summary.before;
  const after = preview?.summary.after;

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
            <span>Cleaning Studio</span>
          </div>
        </a>

        <div className={styles.headerStatus}>
          <span />
          DATA PREPARATION
        </div>
      </header>

      <section className={styles.hero}>
        <div>
          <div className={styles.eyebrow}>07 / DATA CLEANING</div>
          <h1>
            Fix the data.
            <br />
            <em>Keep the evidence.</em>
          </h1>
          <p>
            Review quality issues, choose transparent cleaning
            strategies, preview the impact, then create a clean
            dataset without touching the original upload.
          </p>
        </div>

        <div className={styles.heroCard}>
          <ShieldCheck size={22} />
          <div>
            <span>ORIGINAL DATASET</span>
            <strong>Dataset #{datasetId}</strong>
            <small>Original file remains untouched</small>
          </div>
        </div>
      </section>

      {loading && (
        <section className={styles.loading}>
          <RefreshCw className={styles.spin} size={20} />
          Loading quality signals...
        </section>
      )}

      {error && (
        <section className={styles.error}>
          <strong>Something needs attention</strong>
          <p>{error}</p>
        </section>
      )}

      {!loading && !error && dataset && (
        <>
          <section className={styles.metrics}>
            <div>
              <span>ROWS</span>
              <strong>{dataset.profile.rows ?? "—"}</strong>
            </div>
            <div>
              <span>COLUMNS</span>
              <strong>{dataset.profile.columns ?? "—"}</strong>
            </div>
            <div>
              <span>MISSING VALUES</span>
              <strong>{dataset.quality.total_missing_values ?? 0}</strong>
            </div>
            <div>
              <span>DUPLICATES</span>
              <strong>{dataset.quality.duplicate_rows ?? 0}</strong>
            </div>
          </section>

          <section className={styles.section}>
            <div className={styles.sectionIntro}>
              <div>
                <div className={styles.eyebrow}>01 / MISSING VALUES</div>
                <h2>Choose how to repair missing data.</h2>
              </div>
              <p>
                The strategy is applied per column so categorical and
                numerical fields can be handled differently.
              </p>
            </div>

            {missingColumns.length === 0 ? (
              <div className={styles.cleanNotice}>
                <Check size={18} />
                No missing values detected.
              </div>
            ) : (
              <div className={styles.issueGrid}>
                {missingColumns.map((column) => (
                  <article key={column.name} className={styles.issueCard}>
                    <div>
                      <span className={styles.issueType}>
                        {column.type.toUpperCase()}
                      </span>
                      <h3>{column.name}</h3>
                      <p>{column.missing} missing values</p>
                    </div>

                    <select
                      value={
                        missingStrategiesByColumn[column.name] ||
                        (column.type === "numeric"
                          ? "median"
                          : "mode")
                      }
                      onChange={(event) =>
                        setMissingStrategiesByColumn((current) => ({
                          ...current,
                          [column.name]: event.target.value,
                        }))
                      }
                    >
                      {missingStrategies.map((strategy) => (
                        <option
                          key={strategy.value}
                          value={strategy.value}
                        >
                          {strategy.label} — {strategy.description}
                        </option>
                      ))}
                    </select>
                  </article>
                ))}
              </div>
            )}
          </section>

          <section className={styles.section}>
            <div className={styles.sectionIntro}>
              <div>
                <div className={styles.eyebrow}>02 / DUPLICATES</div>
                <h2>Remove repeated records.</h2>
              </div>
              <p>
                Duplicate detection uses complete-row equality. You can
                review the effect before applying it.
              </p>
            </div>

            <button
              type="button"
              className={`${styles.toggle} ${
                removeDuplicates ? styles.toggleActive : ""
              }`}
              onClick={() => setRemoveDuplicates((value) => !value)}
            >
              <span>{removeDuplicates ? <Check size={15} /> : null}</span>
              <div>
                <strong>Remove duplicate rows</strong>
                <small>
                  {dataset.quality.duplicate_rows ?? 0} currently detected
                </small>
              </div>
            </button>
          </section>

          <section className={styles.section}>
            <div className={styles.sectionIntro}>
              <div>
                <div className={styles.eyebrow}>03 / OUTLIERS</div>
                <h2>Control extreme numerical values.</h2>
              </div>
              <p>
                Cap values to the IQR boundary or remove the affected
                rows. AegisAI shows the exact impact before applying it.
              </p>
            </div>

            {outlierColumns.length === 0 ? (
              <div className={styles.cleanNotice}>
                <Check size={18} />
                No numerical outliers detected.
              </div>
            ) : (
              <div className={styles.issueGrid}>
                {outlierColumns.map(([column, count]) => (
                  <article key={column} className={styles.issueCard}>
                    <div>
                      <span className={styles.issueType}>NUMERIC</span>
                      <h3>{column}</h3>
                      <p>{count} potential outliers</p>
                    </div>

                    <select
                      value={outlierStrategies[column] || ""}
                      onChange={(event) =>
                        setOutlierStrategies((current) => {
                          const next = { ...current };

                          if (event.target.value) {
                            next[column] = event.target.value;
                          } else {
                            delete next[column];
                          }

                          return next;
                        })
                      }
                    >
                      <option value="">Leave unchanged</option>
                      <option value="cap_iqr">
                        Cap to IQR boundaries
                      </option>
                      <option value="remove_rows">
                        Remove affected rows
                      </option>
                    </select>
                  </article>
                ))}
              </div>
            )}
          </section>

          <section className={styles.section}>
            <div className={styles.sectionIntro}>
              <div>
                <div className={styles.eyebrow}>04 / COLUMNS</div>
                <h2>Exclude identifier-like fields.</h2>
              </div>
              <p>
                Dropping a column removes it from the cleaned output.
                This is useful for IDs that should not become ML features.
              </p>
            </div>

            <div className={styles.columnGrid}>
              {columns.map((column) => (
                <button
                  type="button"
                  key={column.name}
                  onClick={() => toggleDropColumn(column.name)}
                  className={`${styles.columnChip} ${
                    dropColumns.includes(column.name)
                      ? styles.columnChipActive
                      : ""
                  }`}
                >
                  {dropColumns.includes(column.name) ? (
                    <Trash2 size={14} />
                  ) : (
                    <span />
                  )}
                  {column.name}
                </button>
              ))}
            </div>
          </section>

          <section className={styles.actionPanel}>
            <div>
              <div className={styles.eyebrow}>05 / REVIEW</div>
              <h2>Preview before you change anything.</h2>
              <p>
                AegisAI will calculate the before/after state without
                modifying the uploaded dataset.
              </p>
            </div>

            <div className={styles.actions}>
              <button
                type="button"
                className={styles.previewButton}
                onClick={runPreview}
                disabled={previewLoading || applyLoading}
              >
                {previewLoading ? (
                  <RefreshCw className={styles.spin} size={17} />
                ) : (
                  <WandSparkles size={17} />
                )}
                {previewLoading ? "Building preview..." : "Preview changes"}
              </button>

              <button
                type="button"
                className={styles.applyButton}
                onClick={applyCleaning}
                disabled={applyLoading || previewLoading}
              >
                {applyLoading ? (
                  <RefreshCw className={styles.spin} size={17} />
                ) : (
                  <FileDown size={17} />
                )}
                {applyLoading ? "Creating dataset..." : "Apply & download"}
              </button>
            </div>
          </section>

          {success && (
            <section className={styles.success}>
              <Check size={18} />
              {success}
            </section>
          )}

          {preview && before && after && (
            <section className={styles.preview}>
              <div className={styles.sectionIntro}>
                <div>
                  <div className={styles.eyebrow}>06 / IMPACT</div>
                  <h2>Before → after.</h2>
                </div>
                <p>
                  This is the exact result of the currently selected
                  cleaning operations.
                </p>
              </div>

              <div className={styles.beforeAfter}>
                <div>
                  <span>BEFORE</span>
                  <strong>{before.rows} rows</strong>
                  <p>
                    {before.missing_values} missing ·{" "}
                    {before.duplicate_rows} duplicates
                  </p>
                </div>

                <div className={styles.arrow}>→</div>

                <div>
                  <span>AFTER</span>
                  <strong>{after.rows} rows</strong>
                  <p>
                    {after.missing_values} missing ·{" "}
                    {after.duplicate_rows} duplicates
                  </p>
                </div>
              </div>

              <div className={styles.changeList}>
                {preview.summary.changes.length === 0 ? (
                  <p>No changes selected.</p>
                ) : (
                  preview.summary.changes.map((change, index) => (
                    <div key={index}>
                      <Check size={15} />
                      <span>
                        {String(change.type || "change").replaceAll(
                          "_",
                          " "
                        )}
                        {change.column
                          ? ` · ${String(change.column)}`
                          : ""}
                        {change.affected_rows !== undefined
                          ? ` · ${String(change.affected_rows)} rows`
                          : ""}
                        {change.affected_values !== undefined
                          ? ` · ${String(change.affected_values)} values`
                          : ""}
                      </span>
                    </div>
                  ))
                )}
              </div>
            </section>
          )}
        </>
      )}

      <footer className={styles.footer}>
        <div>
          <div className={styles.eyebrow}>AEGISAI / CLEANING STUDIO</div>
          <h2>
            Clean with intent.
            <br />
            <em>Preserve the original.</em>
          </h2>
        </div>

        <div className={styles.footerActions}>
          {preview && (
            <button
              type="button"
              className={styles.downloadHint}
              onClick={async () => {
                if (!cleanedDownloadUrl) {
                  setError("Apply the cleaning changes first to create a downloadable file.");
                  return;
                }

                try {
                  setError("");
                  await downloadCleanedFile(
                    cleanedDownloadUrl,
                    `AegisAI_Cleaned_${datasetId}.xlsx`
                  );
                } catch (err) {
                  setError(
                    err instanceof Error
                      ? err.message
                      : "Unable to download the cleaned dataset."
                  );
                }
              }}
            >
              <Download size={16} />
              Download after applying
            </button>
          )}

          <a
            href={`/workspace?id=${datasetId}`}
            className={styles.backButton}
          >
            <ArrowLeft size={17} />
            Back to workspace
          </a>
        </div>
      </footer>
    </main>
  );
}
