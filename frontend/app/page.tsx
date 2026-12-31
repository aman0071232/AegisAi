"use client";
import { useEffect } from "react";
import Link from "next/link";
import { getCurrentUser, logout } from "@/lib/auth";
import { ChangeEvent, useState } from "react";
import { useRouter } from "next/navigation";
import {
  ArrowUpRight,
  Check,
  Database,
  FileSpreadsheet,
  Sparkles,
  Upload,
} from "lucide-react";

import {
  uploadDataset,
} from "@/lib/api";

const pipeline = [
  {
    number: "01",
    title: "Profile",
    description: "Map the structure",
    symbol: "◌",
  },
  {
    number: "02",
    title: "Quality",
    description: "Inspect reliability",
    symbol: "◇",
  },
  {
    number: "03",
    title: "Explore",
    description: "Find patterns",
    symbol: "↗",
  },
  {
    number: "04",
    title: "Detect",
    description: "Surface anomalies",
    symbol: "◈",
  },
  {
    number: "05",
    title: "Synthesize",
    description: "Explain findings",
    symbol: "✦",
  },
];

const capabilities = [
  {
    number: "01",
    title: "Autonomous",
    description:
      "AegisAI determines which analytical tools your question requires.",
  },
  {
    number: "02",
    title: "Grounded",
    description:
      "AI explanations are generated from verified analytical results.",
  },
  {
    number: "03",
    title: "Intelligent",
    description:
      "Statistical analysis and machine learning work together.",
  },
  {
    number: "04",
    title: "Conversational",
    description:
      "Ask your dataset questions using ordinary language.",
  },
];

export default function Home() {
  const router = useRouter();
  const [userName, setUserName] = useState("");

useEffect(() => {
  getCurrentUser()
    .then((user) => {
      setUserName(user.name);
    })
    .catch(() => {
      setUserName("");
    });
}, []);

  const [file, setFile] =
    useState<File | null>(null);

  const [uploading, setUploading] =
    useState(false);

  const [error, setError] =
    useState("");

  const handleFileChange = (
    event: ChangeEvent<HTMLInputElement>
  ) => {
    const selectedFile =
      event.target.files?.[0];

    if (!selectedFile) {
      return;
    }

    const allowedExtensions = [
      ".csv",
      ".xlsx",
      ".xls",
    ];

    const extension =
      selectedFile.name
        .slice(
          selectedFile.name.lastIndexOf(".")
        )
        .toLowerCase();

    if (!allowedExtensions.includes(extension)) {
      setError(
        "Please select a CSV, XLSX or XLS file."
      );

      setFile(null);

      return;
    }

    setFile(selectedFile);
    setError("");
  };

  const handleUpload = async () => {
    if (!file) {
      setError(
        "Select a dataset before uploading."
      );

      return;
    }

    try {
      setUploading(true);
      setError("");

      const result =
        await uploadDataset(file);

      /*
       * The dataset has successfully reached
       * the FastAPI backend and PostgreSQL.
       *
       * Now move directly into the
       * Intelligence Workspace.
       */
      router.push(
        `/workspace?id=${result.id}`
      );
    } catch (uploadError) {
      setError(
        uploadError instanceof Error
          ? uploadError.message
          : "Dataset upload failed."
      );

      setUploading(false);
    }
  };

  return (
    <main className="aegis-page">

      {/* =====================================================
          BACKGROUND
      ===================================================== */}

      <div className="background-art">
        <div className="background-circle circle-one" />
        <div className="background-circle circle-two" />
        <div className="background-grid" />
      </div>

      {/* =====================================================
          NAVIGATION
      ===================================================== */}

      <nav className="site-nav">

        <div className="nav-left">

          <div className="aegis-symbol">
            A
          </div>

          <div className="brand-name">
            AEGIS<span>AI</span>
          </div>

        </div>

        <div className="nav-center">
          <span className="nav-index">
            01
          </span>

          Intelligence platform
        </div>

        <div className="nav-right">
  {userName ? (
    <>
      <span className="live-dot" />

      <span className="nav-user-name">
        {userName}
      </span>

      <Link
        href="/workspace/datasets"
        className="nav-login whitespace-nowrap inline-flex items-center gap-1.5"
      >
        <Database size={14} aria-hidden="true" className="hidden sm:block" />
        My Datasets
      </Link>

      <button
        className="nav-auth-button"
        onClick={() => {
          logout();
          window.location.replace("/");
        }}
      >
        Logout
      </button>
    </>
  ) : (
    <>
      <Link href="/login" className="nav-login">
        Login
      </Link>

      <Link href="/register" className="nav-auth-button">
        Create account
      </Link>
    </>
  )}
</div>

      </nav>

      <div className="page-container">

        {/* =====================================================
            HERO
        ===================================================== */}

        <section className="hero">

          <div className="hero-topline">
            <span>
              AI DATA INTELLIGENCE
            </span>

            <span>
              2026
            </span>
          </div>

          <div className="hero-label">
            <span className="label-line" />

            AUTONOMOUS ANALYSIS ENGINE
          </div>

          <h1>
            Understand
            <br />
            <span>
              your data.
            </span>
          </h1>

          <div className="hero-bottom">

            <p>
              AegisAI turns raw datasets into
              structured intelligence through
              statistical analysis, machine
              learning and grounded AI reasoning.
            </p>

            <div className="hero-mark">

              <div className="mark-ring">
                <Sparkles size={19} />
              </div>

              <span className="mark-text">
                SCROLL TO
                <br />
                EXPLORE
              </span>

            </div>

          </div>

        </section>

        {/* =====================================================
            WORKSPACE HEADER
        ===================================================== */}

        <div className="section-divider">

          <span>
            THE WORKSPACE
          </span>

          <span>
            01 / 03
          </span>

        </div>

        {/* =====================================================
            UPLOAD WORKSPACE
        ===================================================== */}

        <section className="workspace">

          {/* UPLOAD AREA */}

          <div className="workspace-main">

            <div className="section-intro">

              <span className="section-number">
                01
              </span>

              <div>

                <div className="small-heading">
                  DATA SOURCE
                </div>

                <h2>
                  Start with
                  <br />
                  your dataset.
                </h2>

              </div>

            </div>

            <label
              className={`upload-area ${
                uploading
                  ? "uploading"
                  : ""
              }`}
            >

              <input
                type="file"
                accept=".csv,.xlsx,.xls"
                onChange={
                  handleFileChange
                }
                disabled={uploading}
              />

              <div className="upload-corner corner-tl" />
              <div className="upload-corner corner-br" />

              <div className="upload-center">

                <div
                  className={`upload-icon ${
                    uploading
                      ? "upload-icon-loading"
                      : ""
                  }`}
                >
                  {uploading ? (
                    <div className="upload-spinner" />
                  ) : (
                    <Upload size={27} />
                  )}
                </div>

                {uploading ? (
                  <>
                    <div className="upload-title">
                      Initializing intelligence
                    </div>

                    <div className="upload-subtitle">
                      Uploading and preparing
                      your dataset...
                    </div>
                  </>
                ) : file ? (
                  <>
                    <div className="file-name">
                      {file.name}
                    </div>

                    <div className="file-selected">
                      <span>
                        <Check size={12} />
                      </span>

                      Dataset selected
                    </div>
                  </>
                ) : (
                  <>
                    <div className="upload-title">
                      Drop your dataset
                    </div>

                    <div className="upload-subtitle">
                      or click anywhere to browse
                    </div>
                  </>
                )}

                <div className="file-types">

                  <span>
                    CSV
                  </span>

                  <span>
                    ·
                  </span>

                  <span>
                    XLSX
                  </span>

                  <span>
                    ·
                  </span>

                  <span>
                    XLS
                  </span>

                </div>

              </div>

            </label>

            <button
              onClick={handleUpload}
              disabled={
                !file ||
                uploading
              }
              className="initialize-button"
            >

              <span>
                {uploading
                  ? "Preparing workspace..."
                  : "Initialize dataset"}
              </span>

              <ArrowUpRight
                size={20}
                className={
                  uploading
                    ? "animate-pulse"
                    : ""
                }
              />

            </button>

            {error && (
              <div className="mt-4 border border-[#7e3f32]/20 bg-[#7e3f32]/5 p-4 text-[#7e3f32]">

                <div className="flex items-start gap-3">

                  <div className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-[#7e3f32] text-xs font-bold text-white">
                    !
                  </div>

                  <div>
                    <p className="text-xs font-semibold">
                      Upload failed
                    </p>

                    <p className="mt-1 text-[11px] leading-5 text-[#916a61]">
                      {error}
                    </p>
                  </div>

                </div>

              </div>
            )}

            <div className="mt-4 flex items-center gap-3 text-[9px] font-semibold tracking-[0.1em] text-[#929890]">

              <Database size={12} />

              <span>
                YOUR DATA STAYS CONNECTED TO
                THIS ANALYSIS SESSION
              </span>

            </div>

          </div>

          {/* PIPELINE */}

          <aside className="workspace-side">

            <div className="side-header">

              <div>

                <div className="small-heading">
                  INTELLIGENCE PIPELINE
                </div>

                <h3>
                  Investigation
                  <br />
                  engine.
                </h3>

              </div>

              <div className="engine-status">

                <span />

                {uploading
                  ? "RUNNING"
                  : "READY"}

              </div>

            </div>

            <div className="pipeline">

              {pipeline.map(
                (step, index) => (
                  <div
                    className={`pipeline-row ${
                      uploading &&
                      index === 0
                        ? "pipeline-running"
                        : ""
                    }`}
                    key={step.number}
                  >

                    <div className="pipeline-number">
                      {step.number}
                    </div>

                    <div className="pipeline-symbol">
                      {step.symbol}
                    </div>

                    <div className="pipeline-copy">

                      <strong>
                        {step.title}
                      </strong>

                      <span>
                        {step.description}
                      </span>

                    </div>

                    <div className="pipeline-indicator">

                      <span />

                    </div>

                  </div>
                )
              )}

            </div>

            <div className="pipeline-footer">

              <span>
                LANGGRAPH
                ORCHESTRATION
              </span>

              <span>
                GEMINI
              </span>

            </div>

          </aside>

        </section>

        {/* =====================================================
            EXPLANATION
        ===================================================== */}

        <section className="ask-section">

          <div className="ask-heading">

            <div className="ask-number">
              02
            </div>

            <div>

              <div className="small-heading">
                WHAT HAPPENS NEXT
              </div>

              <h2>
                Your data.
                <br />
                <span className="text-[#173b32]">
                  Investigated.
                </span>
              </h2>

              <p>
                Once uploaded, AegisAI builds a
                dedicated intelligence workspace
                around your dataset.
              </p>

            </div>

          </div>

          <div className="mt-14 grid gap-px overflow-hidden border border-[#d8d5cc] bg-[#d8d5cc] md:grid-cols-3">

            <ProcessCard
              number="01"
              icon={
                <FileSpreadsheet
                  size={20}
                />
              }
              title="Understand"
              description="Map columns, types, distributions and dataset structure."
            />

            <ProcessCard
              number="02"
              icon={
                <Sparkles size={20} />
              }
              title="Investigate"
              description="Run statistical analysis, EDA and machine-learning tools."
            />

            <ProcessCard
              number="03"
              icon={
                <ArrowUpRight size={20} />
              }
              title="Explain"
              description="Turn verified results into clear, grounded intelligence."
            />

          </div>

        </section>

        {/* =====================================================
            CAPABILITIES
        ===================================================== */}

        <section className="capabilities">

          <div className="section-divider">

            <span>
              WHY AEGISAI
            </span>

            <span>
              03 / 03
            </span>

          </div>

          <div className="capability-heading">

            <h2>
              Beyond the
              <br />
              <span>
                dashboard.
              </span>
            </h2>

            <p>
              AegisAI combines deterministic
              analytics with AI reasoning to
              create a new way of interacting
              with data.
            </p>

          </div>

          <div className="capability-grid">

            {capabilities.map(
              (capability) => (
                <div
                  className="capability-card"
                  key={
                    capability.number
                  }
                >

                  <span>
                    {capability.number}
                  </span>

                  <div className="capability-symbol">
                    ✦
                  </div>

                  <h3>
                    {capability.title}
                  </h3>

                  <p>
                    {capability.description}
                  </p>

                  <div className="capability-arrow">
                    ↗
                  </div>

                </div>
              )
            )}

          </div>

        </section>

        {/* =====================================================
            FOOTER
        ===================================================== */}

        <footer className="site-footer">

          <div className="footer-brand">

            <div className="footer-symbol">
              A
            </div>

            <strong>
              AEGIS<span>AI</span>
            </strong>

          </div>

          <div>
            Autonomous Data Intelligence
          </div>

          <div>
            © 2026
          </div>

        </footer>

      </div>

    </main>
  );
}


/* =========================================================
   PROCESS CARD
========================================================= */

function ProcessCard({
  number,
  icon,
  title,
  description,
}: {
  number: string;
  icon: React.ReactNode;
  title: string;
  description: string;
}) {
  return (
    <div className="group bg-[#f8f6f0] p-7 transition hover:bg-[#e7eddc] lg:p-9">

      <div className="flex items-center justify-between">

        <span className="font-mono text-[9px] text-[#929890]">
          {number}
        </span>

        <div className="flex h-10 w-10 items-center justify-center bg-[#173b32] text-[#f1eee6] transition group-hover:rotate-6">
          {icon}
        </div>

      </div>

      <h3 className="mt-12 font-[var(--display)] text-2xl font-semibold tracking-tight">
        {title}
      </h3>

      <p className="mt-3 max-w-xs text-sm leading-6 text-[#6d756e]">
        {description}
      </p>

    </div>
  );
}
