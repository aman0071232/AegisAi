"use client";

import { useEffect, useMemo, useState } from "react";
import {
  ArrowLeft,
  BarChart3,
  CalendarDays,
  CheckCircle2,
  Download,
  RefreshCw,
  TrendingUp,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { getAuthHeaders } from "@/lib/auth";
import styles from "./forecast.module.css";

type ForecastInfo = {
  dataset_id: number;
  dataset_name: string;
  rows: number;
  date_columns: string[];
  numeric_columns: string[];
  recommended_date_column: string | null;
  recommended_target_column: string | null;
  supported_frequencies: { value: string; label: string }[];
};

type ForecastPoint = {
  date: string;
  value: number;
};

type ForecastResponse = {
  dataset_id: number;
  dataset_name: string;
  status: string;
  target_column: string;
  date_column: string;
  frequency: string;
  frequency_label: string;
  horizon: number;
  model: string;
  training_periods: number;
  training_start: string;
  training_end: string;
  seasonal_period: number | null;
  validation: {
    available: boolean;
    holdout_periods?: number;
    mae?: number;
    rmse?: number;
    mape?: number | null;
    reason?: string;
  };
  summary: {
    last_observed: number;
    forecast_mean: number;
    forecast_min: number;
    forecast_max: number;
    change_vs_last_observed: number;
  };
  historical: ForecastPoint[];
  forecast: ForecastPoint[];
};

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

function number(value: unknown, digits = 2) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  return n.toLocaleString("en-IN", {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  });
}

function dateLabel(value: string) {
  const date = new Date(`${value}T00:00:00`);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleDateString("en-IN", {
    day: "2-digit",
    month: "short",
    year: "numeric",
  });
}

export default function ForecastPage() {
  const [datasetId, setDatasetId] = useState("");
  const [info, setInfo] = useState<ForecastInfo | null>(null);
  const [dateColumn, setDateColumn] = useState("");
  const [targetColumn, setTargetColumn] = useState("");
  const [frequency, setFrequency] = useState("auto");
  const [horizon, setHorizon] = useState(30);

  const [result, setResult] = useState<ForecastResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    setDatasetId(params.get("id") || "");
  }, []);

  useEffect(() => {
    if (!datasetId) return;

    let cancelled = false;

    async function loadInfo() {
      try {
        setLoading(true);
        setError("");

        const response = await fetch(
          `${API_BASE}/datasets/${datasetId}/forecast/info`,
          { cache: "no-store", headers: getAuthHeaders() }
        );

        const data = await response.json();

        if (!response.ok) {
          throw new Error(
            data?.detail || `Forecast info failed (${response.status})`
          );
        }

        if (cancelled) return;

        setInfo(data);
        setDateColumn(data.recommended_date_column || data.date_columns[0] || "");
        setTargetColumn(
          data.recommended_target_column || data.numeric_columns[0] || ""
        );
        setFrequency(data.supported_frequencies?.[0]?.value || "auto");
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error ? err.message : "Unable to load Forecast Studio."
          );
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    loadInfo();

    return () => {
      cancelled = true;
    };
  }, [datasetId]);

  const chartData = useMemo(() => {
    if (!result) return [];

    const map = new Map<
      string,
      { date: string; historical: number | null; forecast: number | null }
    >();

    result.historical.forEach((item) => {
      map.set(item.date, {
        date: item.date,
        historical: item.value,
        forecast: null,
      });
    });

    result.forecast.forEach((item) => {
      const current = map.get(item.date);

      map.set(item.date, {
        date: item.date,
        historical: current?.historical ?? null,
        forecast: item.value,
      });
    });

    if (result.historical.length && result.forecast.length) {
      const last = result.historical[result.historical.length - 1];
      const current = map.get(last.date);

      map.set(last.date, {
        date: last.date,
        historical: last.value,
        forecast: current?.forecast ?? last.value,
      });
    }

    return Array.from(map.values()).sort((a, b) =>
      a.date.localeCompare(b.date)
    );
  }, [result]);

  async function generateForecast() {
    if (!datasetId || !dateColumn || !targetColumn || running) return;

    try {
      setRunning(true);
      setError("");

      const response = await fetch(
        `${API_BASE}/datasets/${datasetId}/forecast`,
        {
          method: "POST",
          headers: { ...getAuthHeaders(), "Content-Type": "application/json" },
          body: JSON.stringify({
            date_column: dateColumn,
            target_column: targetColumn,
            frequency,
            horizon,
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data?.detail || `Forecast failed (${response.status})`
        );
      }

      setResult(data);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Unable to generate forecast."
      );
    } finally {
      setRunning(false);
    }
  }

  function exportCsv() {
    if (!result) return;

    const rows = [
      ["date", "type", "value"],
      ...result.historical.map((item) => [item.date, "historical", item.value]),
      ...result.forecast.map((item) => [item.date, "forecast", item.value]),
    ];

    const csv = rows
      .map((row) =>
        row
          .map((value) => `"${String(value).replaceAll('"', '""')}"`)
          .join(",")
      )
      .join("\n");

    const url = URL.createObjectURL(
      new Blob([csv], { type: "text/csv;charset=utf-8" })
    );

    const link = document.createElement("a");
    link.href = url;
    link.download = `aegisai_${result.target_column}_forecast.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  if (!datasetId) {
    return (
      <main className={styles.page}>
        <div className={styles.empty}>
          <TrendingUp size={32} />
          <h1>Dataset not selected</h1>
          <p>Open Forecast Studio from a dataset workspace.</p>
        </div>
      </main>
    );
  }

  return (
    <main className={styles.page}>
      <header className={styles.topbar}>
        <a href={`/workspace?id=${datasetId}`} className={styles.brand}>
          <span className={styles.brandMark}>A</span>
          <span>
            <strong>AegisAI</strong>
            <small>FORECAST STUDIO</small>
          </span>
        </a>

        <span className={styles.verified}>
          <i />
          VERIFIED FORECAST
        </span>
      </header>

      <section className={styles.hero}>
        <div>
          <div className={styles.eyebrow}>07 / FORECASTING</div>
          <h1>
            See what the
            <br />
            <em>trend suggests next.</em>
          </h1>
          <p>
            Turn dated observations into a verified time-series forecast.
            AegisAI evaluates the model on held-out periods before projecting
            the requested horizon.
          </p>
        </div>

        <div className={styles.heroCard}>
          <TrendingUp size={25} />
          <span>ACTIVE DATASET</span>
          <strong>{info?.dataset_name || `Dataset #${datasetId}`}</strong>
          <small>{info ? `${number(info.rows, 0)} rows` : "Loading..."}</small>
        </div>
      </section>

      {loading && (
        <div className={styles.message}>
          <RefreshCw className={styles.spin} size={18} />
          Preparing Forecast Studio...
        </div>
      )}

      {error && (
        <div className={styles.error}>
          <strong>Forecasting error</strong>
          <p>{error}</p>
        </div>
      )}

      {!loading && info && (
        <>
          <section className={styles.section}>
            <div className={styles.sectionTitle}>
              <div>
                <div className={styles.eyebrow}>01 / FORECAST SETUP</div>
                <h2>Choose the signal.</h2>
              </div>
              <p>
                Numerical forecasting is computed by the backend model. Gemini
                is not used to generate forecast values.
              </p>
            </div>

            <div className={styles.controls}>
              <label>
                <span><CalendarDays size={14} /> DATE COLUMN</span>
                <select value={dateColumn} onChange={(e) => setDateColumn(e.target.value)}>
                  {info.date_columns.map((column) => (
                    <option key={column} value={column}>{column}</option>
                  ))}
                </select>
              </label>

              <label>
                <span><BarChart3 size={14} /> TARGET SIGNAL</span>
                <select value={targetColumn} onChange={(e) => setTargetColumn(e.target.value)}>
                  {info.numeric_columns.map((column) => (
                    <option key={column} value={column}>{column}</option>
                  ))}
                </select>
              </label>

              <label>
                <span><TrendingUp size={14} /> FREQUENCY</span>
                <select value={frequency} onChange={(e) => setFrequency(e.target.value)}>
                  {info.supported_frequencies.map((option) => (
                    <option key={option.value} value={option.value}>
                      {option.label}
                    </option>
                  ))}
                </select>
              </label>

              <label>
                <span>FORECAST HORIZON</span>
                <select value={horizon} onChange={(e) => setHorizon(Number(e.target.value))}>
                  {[7, 14, 30, 60, 90, 180, 365].map((value) => (
                    <option key={value} value={value}>
                      {value} periods
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className={styles.controlFooter}>
              <span>
                <CheckCircle2 size={17} />
                Chronological holdout validation
              </span>

              <button
                type="button"
                onClick={generateForecast}
                disabled={running || !dateColumn || !targetColumn}
              >
                {running ? (
                  <>
                    <RefreshCw className={styles.spin} size={16} />
                    Computing...
                  </>
                ) : (
                  <>
                    <TrendingUp size={16} />
                    Generate forecast
                  </>
                )}
              </button>
            </div>
          </section>

          {result && (
            <>
              <section className={styles.section}>
                <div className={styles.sectionTitle}>
                  <div>
                    <div className={styles.eyebrow}>02 / FORECAST RESULT</div>
                    <h2>{result.target_column} into the future.</h2>
                  </div>

                  <button
                    type="button"
                    className={styles.export}
                    onClick={exportCsv}
                  >
                    <Download size={15} />
                    Export CSV
                  </button>
                </div>

                <div className={styles.metrics}>
                  <div><span>MODEL</span><strong>{result.model}</strong></div>
                  <div><span>FREQUENCY</span><strong>{result.frequency_label}</strong></div>
                  <div><span>TRAINING PERIODS</span><strong>{number(result.training_periods, 0)}</strong></div>
                  <div><span>HORIZON</span><strong>{result.horizon}</strong></div>
                </div>

                <div className={styles.chartCard}>
                  <div className={styles.chartHeader}>
                    <div>
                      <span>HISTORICAL + FORECAST</span>
                      <h3>Observed signal and projected path</h3>
                    </div>
                  </div>

                  <ResponsiveContainer width="100%" height={430}>
                    <LineChart data={chartData} margin={{ top: 15, right: 20, left: 5, bottom: 15 }}>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} />
                      <XAxis
                        dataKey="date"
                        tickFormatter={dateLabel}
                        minTickGap={35}
                        tick={{ fontSize: 11 }}
                      />
                      <YAxis
                        tick={{ fontSize: 11 }}
                        tickFormatter={(value) => number(value, 0)}
                      />
                      <Tooltip
                        labelFormatter={(value) => dateLabel(String(value))}
                      />
                      <Legend />
                      <Line
                        type="monotone"
                        dataKey="historical"
                        name="Historical"
                        dot={false}
                        strokeWidth={2}
                        connectNulls
                      />
                      <Line
                        type="monotone"
                        dataKey="forecast"
                        name="Forecast"
                        dot={false}
                        strokeWidth={3}
                        strokeDasharray="7 5"
                        connectNulls
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </section>

              <section className={styles.section}>
                <div className={styles.eyebrow}>03 / FORECAST INTELLIGENCE</div>
                <h2 className={styles.largeTitle}>Read the projection.</h2>

                <div className={styles.insights}>
                  <article>
                    <span>LAST OBSERVED</span>
                    <strong>{number(result.summary.last_observed)}</strong>
                    <p>Final value in the historical series.</p>
                  </article>

                  <article>
                    <span>FORECAST AVERAGE</span>
                    <strong>{number(result.summary.forecast_mean)}</strong>
                    <p>Mean across the forecast horizon.</p>
                  </article>

                  <article>
                    <span>FORECAST RANGE</span>
                    <strong>
                      {number(result.summary.forecast_min)} — {number(result.summary.forecast_max)}
                    </strong>
                    <p>Projected minimum and maximum.</p>
                  </article>

                  <article>
                    <span>CHANGE VS LAST</span>
                    <strong>
                      {result.summary.change_vs_last_observed >= 0 ? "+" : ""}
                      {number(result.summary.change_vs_last_observed)}%
                    </strong>
                    <p>First projected period relative to the last observed value.</p>
                  </article>
                </div>
              </section>

              <section className={styles.validation}>
                <CheckCircle2 size={24} />
                <div>
                  <div className={styles.eyebrow}>04 / MODEL VALIDATION</div>
                  <h2>Tested before projection.</h2>
                  <p>
                    {result.validation.available
                      ? `The model was evaluated on ${result.validation.holdout_periods} held-out chronological periods before final fitting.`
                      : result.validation.reason || "Validation was not available for this series."}
                  </p>
                </div>

                {result.validation.available && (
                  <div className={styles.validationMetrics}>
                    <div><span>MAE</span><strong>{number(result.validation.mae)}</strong></div>
                    <div><span>RMSE</span><strong>{number(result.validation.rmse)}</strong></div>
                    <div>
                      <span>MAPE</span>
                      <strong>
                        {result.validation.mape == null ? "—" : `${number(result.validation.mape)}%`}
                      </strong>
                    </div>
                  </div>
                )}
              </section>
            </>
          )}
        </>
      )}

      <footer className={styles.footer}>
        <div>
          <div className={styles.eyebrow}>AEGISAI / FORECAST STUDIO</div>
          <h2>Evidence first.<br /><em>Projection second.</em></h2>
        </div>

        <a href={`/workspace?id=${datasetId}`} className={styles.back}>
          <ArrowLeft size={16} />
          Back to workspace
        </a>
      </footer>
    </main>
  );
}
