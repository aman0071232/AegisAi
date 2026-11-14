"use client";

import {
  Activity,
  ArrowLeft,
  ArrowUp,
  Bot,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Database,
  GitBranch,
  MessageSquare,
  ShieldCheck,
  Sparkles,
  User,
  Wrench,
  XCircle,
} from "lucide-react";
import { FormEvent, useEffect, useMemo, useState } from "react";
import { getAuthHeaders } from "@/lib/auth";
import styles from "./analyst.module.css";

type MessageSource =
  | "gemini"
  | "local_verified_analysis"
  | undefined;

type ToolStep = {
  tool?: string;
  columns?: string[];
  status?: string;
  result?: unknown;
};

type AgentResponse = {
  answer?: string;
  planner?: string;
  answer_source?: MessageSource;
  source?: MessageSource;
  tools_executed?: number;
  plan?: ToolStep[];
  results?: ToolStep[];
  conversation_id?: string;
  conversation_messages?: number;
};

type Message = {
  role: "user" | "assistant";
  content: string;
  source?: MessageSource;
  planner?: string;
  toolsExecuted?: number;
  plan?: ToolStep[];
};

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

const QUICK_PROMPTS = [
  "Analyze this dataset and tell me the most important findings.",
  "What are the main data quality issues I should fix?",
  "Which numeric relationships are strongest?",
  "Are there unusual records that I should investigate?",
];

function renderInlineMarkdown(text: string) {
  const parts = text.split(/(\*\*.*?\*\*|\*.*?\*|`.*?`)/);

  return parts.map((part, index) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={index}>{part.slice(2, -2)}</strong>;
    }

    if (part.startsWith("*") && part.endsWith("*")) {
      return <em key={index}>{part.slice(1, -1)}</em>;
    }

    if (part.startsWith("`") && part.endsWith("`")) {
      return <code key={index}>{part.slice(1, -1)}</code>;
    }

    return <span key={index}>{part}</span>;
  });
}

function renderMarkdown(content: string) {
  return content.split("\n").map((line, index) => {
    const trimmed = line.trim();

    if (!trimmed) {
      return <div key={index} className={styles.markdownSpacer} />;
    }

    if (trimmed.startsWith("### ")) {
      return (
        <h3 key={index} className={styles.markdownHeading}>
          {trimmed.slice(4)}
        </h3>
      );
    }

    if (trimmed.startsWith("## ")) {
      return (
        <h3 key={index} className={styles.markdownHeading}>
          {trimmed.slice(3)}
        </h3>
      );
    }

    if (trimmed.startsWith("# ")) {
      return (
        <h3 key={index} className={styles.markdownHeading}>
          {trimmed.slice(2)}
        </h3>
      );
    }

    if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
      return (
        <div key={index} className={styles.markdownBullet}>
          <span className={styles.bulletMark}>•</span>
          <span>{renderInlineMarkdown(trimmed.slice(2))}</span>
        </div>
      );
    }

    return (
      <p key={index} className={styles.markdownParagraph}>
        {renderInlineMarkdown(trimmed)}
      </p>
    );
  });
}

function SourceBadge({ source }: { source?: MessageSource }) {
  if (source === "gemini") {
    return (
      <div className={`${styles.sourceBadge} ${styles.geminiBadge}`}>
        <Sparkles size={13} />
        Gemini + verified evidence
      </div>
    );
  }

  if (source === "local_verified_analysis") {
    return (
      <div className={`${styles.sourceBadge} ${styles.localBadge}`}>
        <ShieldCheck size={13} />
        Verified local analysis
      </div>
    );
  }

  return (
    <div className={styles.sourceBadge}>
      <ShieldCheck size={13} />
      Grounded analysis
    </div>
  );
}

function toolLabel(tool?: string) {
  return (tool || "analysis tool")
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function ToolTrace({
  plan = [],
  results = [],
}: {
  plan?: ToolStep[];
  results?: ToolStep[];
}) {
  const [open, setOpen] = useState(false);

  const steps = useMemo(() => {
    const source = results.length ? results : plan;
    const seen = new Set<string>();

    return source.filter((item) => {
      const key = item.tool || JSON.stringify(item);
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
  }, [plan, results]);

  if (!steps.length) return null;

  return (
    <div className={styles.trace}>
      <button
        className={styles.traceHeader}
        type="button"
        onClick={() => setOpen((value) => !value)}
      >
        <div className={styles.traceTitle}>
          <Activity size={14} />
          <span>Investigation trace</span>
          <b>{steps.length} tools</b>
        </div>

        {open ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
      </button>

      {open && (
        <div className={styles.traceBody}>
          {steps.map((step, index) => (
            <div className={styles.traceStep} key={`${step.tool}-${index}`}>
              <div className={styles.traceIcon}>
                {step.status === "error" ? (
                  <XCircle size={13} />
                ) : (
                  <Check size={13} />
                )}
              </div>

              <div className={styles.traceContent}>
                <strong>{toolLabel(step.tool)}</strong>

                {step.columns?.length ? (
                  <span>{step.columns.join(", ")}</span>
                ) : (
                  <span>Executed against dataset evidence</span>
                )}
              </div>

              <small>
                {step.status === "error" ? "Failed" : "Verified"}
              </small>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function AnalystPage() {
  const [datasetId, setDatasetId] = useState<string | null>(null);
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [conversationId, setConversationId] = useState<string | null>(null);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const id = params.get("id");
    setDatasetId(id);

    if (!id) return;

    const storageKey = `aegisai-analyst-${id}`;
    const savedConversationId = window.localStorage.getItem(
      `${storageKey}-conversation-id`
    );
    const savedMessages = window.localStorage.getItem(
      `${storageKey}-messages`
    );

    if (savedConversationId) {
      setConversationId(savedConversationId);
    }

    if (savedMessages) {
      try {
        const parsed = JSON.parse(savedMessages) as Message[];
        if (Array.isArray(parsed) && parsed.length) {
          setMessages(parsed);
          return;
        }
      } catch {
        window.localStorage.removeItem(`${storageKey}-messages`);
      }
    }

    setMessages([
      {
        role: "assistant",
        content:
          "I’m AegisAI Analyst. Ask me about the uploaded dataset and I’ll investigate it with verified analytical tools before explaining the result.",
        source: "local_verified_analysis",
      },
    ]);
  }, []);

  useEffect(() => {
    if (!datasetId || !messages.length) return;
    window.localStorage.setItem(
      `aegisai-analyst-${datasetId}-messages`,
      JSON.stringify(messages)
    );
  }, [datasetId, messages]);

  function startNewConversation() {
    if (!datasetId || loading) return;

    const storageKey = `aegisai-analyst-${datasetId}`;
    window.localStorage.removeItem(`${storageKey}-conversation-id`);

    const nextMessages: Message[] = [
      {
        role: "assistant",
        content:
          "New conversation started. I’m ready to investigate this dataset with verified analytical tools.",
        source: "local_verified_analysis",
      },
    ];

    window.localStorage.setItem(
      `${storageKey}-messages`,
      JSON.stringify(nextMessages)
    );

    setConversationId(null);
    setMessages(nextMessages);
    setQuestion("");
    setError("");
  }

  async function askQuestion(text: string) {
    const trimmed = text.trim();

    if (!trimmed || !datasetId || loading) return;

    setError("");
    setQuestion("");

    setMessages((current) => [
      ...current,
      { role: "user", content: trimmed },
    ]);

    setLoading(true);

    try {
      const requestHeaders = new Headers(getAuthHeaders());
      requestHeaders.set("Content-Type", "application/json");

      const response = await fetch(
        `${API_BASE}/datasets/${datasetId}/agent`,
        {
          method: "POST",
          headers: requestHeaders,
          body: JSON.stringify({
            question: trimmed,
            conversation_id: conversationId,
          }),
        }
      );

      const data: AgentResponse = await response.json();

      if (!response.ok) {
        throw new Error(
          (data as { detail?: string })?.detail ||
            `Analyst request failed: ${response.status}`
        );
      }

      if (data.conversation_id) {
        setConversationId(data.conversation_id);
        window.localStorage.setItem(
          `aegisai-analyst-${datasetId}-conversation-id`,
          data.conversation_id
        );
      }

      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          content:
            data.answer ||
            "The analyst returned an empty response.",
          source:
            data.answer_source ||
            data.source ||
            "local_verified_analysis",
          planner: data.planner,
          toolsExecuted:
            typeof data.tools_executed === "number"
              ? data.tools_executed
              : undefined,
          plan: data.plan || data.results || [],
        },
      ]);
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "Unable to reach the AI Analyst.";

      setError(message);

      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          content:
            "I couldn't complete that analysis request. Please try again.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    askQuestion(question);
  }

  if (!datasetId) {
    return (
      <main className={styles.page}>
        <section className={styles.errorState}>
          <strong>Dataset not selected</strong>
          <p>
            Open the Analyst from a workspace so AegisAI knows which
            dataset to analyze.
          </p>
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
        <a href={`/workspace?id=${datasetId}`} className={styles.brand}>
          <div className={styles.brandMark}>A</div>
          <div>
            <div className={styles.brandName}>AegisAI</div>
            <div className={styles.brandSubtitle}>AI Analyst</div>
          </div>
        </a>

        <div className={styles.headerCenter}>
          <GitBranch size={13} />
          LangGraph Agent
        </div>

        <div className={styles.headerStatus}>
          <span className={styles.statusDot} />
          GROUNDED ANALYSIS
        </div>
      </header>

      <section className={styles.hero}>
        <div>
          <div className={styles.eyebrow}>06 / AI ANALYST</div>

          <h1>
            Ask the data.
            <br />
            <span>Not the model.</span>
          </h1>

          <p>
            AegisAI plans an investigation, runs analytical tools against
            the dataset, and uses those verified results as evidence for
            the final answer.
          </p>
        </div>

        <div className={styles.datasetCard}>
          <div className={styles.datasetIcon}>
            <Database size={21} />
          </div>

          <div>
            <span>ACTIVE DATASET</span>
            <strong>Dataset #{datasetId}</strong>
          </div>

          <div className={styles.livePill}>
            <span />
            LIVE
          </div>
        </div>
      </section>

      <section className={styles.workspace}>
        <div className={styles.chatHeader}>
          <div>
            <div className={styles.eyebrow}>CONVERSATION</div>
            <h2>Investigate the dataset.</h2>
          </div>

          <div className={styles.agentCapabilities}>
            <span>
              <Wrench size={13} />
              Tool-driven
            </span>
            <span>
              <ShieldCheck size={13} />
              Evidence grounded
            </span>
            <button
              type="button"
              onClick={startNewConversation}
              disabled={loading}
              className={styles.newConversationButton}
            >
              <MessageSquare size={13} />
              New conversation
            </button>
          </div>
        </div>

        <div className={styles.chatShell}>
          <div className={styles.messages}>
            {messages.map((message, index) => (
              <div
                key={`${message.role}-${index}`}
                className={
                  message.role === "user"
                    ? styles.messageRowUser
                    : styles.messageRowAssistant
                }
              >
                <div
                  className={
                    message.role === "user"
                      ? styles.avatarUser
                      : styles.avatarAssistant
                  }
                >
                  {message.role === "user" ? (
                    <User size={15} />
                  ) : (
                    <Bot size={17} />
                  )}
                </div>

                <div
                  className={
                    message.role === "user"
                      ? styles.messageUser
                      : styles.messageAssistant
                  }
                >
                  {message.role === "assistant" && (
                    <div className={styles.answerTop}>
                      <SourceBadge source={message.source} />

                      {message.toolsExecuted !== undefined && (
                        <span className={styles.toolCount}>
                          {message.toolsExecuted} tools executed
                        </span>
                      )}
                    </div>
                  )}

                  {message.role === "assistant" ? (
                    <div className={styles.markdownContent}>
                      {renderMarkdown(message.content)}
                    </div>
                  ) : (
                    <p className={styles.userText}>{message.content}</p>
                  )}

                  {message.role === "assistant" && (
                    <ToolTrace plan={message.plan} />
                  )}

                  {message.role === "assistant" && message.planner && (
                    <div className={styles.plannerLine}>
                      <Bot size={12} />
                      Planner:{" "}
                      <strong>
                        {message.planner === "gemini"
                          ? "Gemini"
                          : "Local verified planner"}
                      </strong>
                    </div>
                  )}
                </div>
              </div>
            ))}

            {loading && (
              <div className={styles.messageRowAssistant}>
                <div className={styles.avatarAssistant}>
                  <Bot size={17} />
                </div>

                <div className={styles.messageAssistant}>
                  <div className={styles.analysisStatus}>
                    <span className={styles.typingDot} />
                    <span className={styles.typingDot} />
                    <span className={styles.typingDot} />

                    <span className={styles.typingText}>
                      Planning investigation → running tools → verifying evidence…
                    </span>
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className={styles.quickArea}>
            <div className={styles.quickLabel}>
              <MessageSquare size={14} />
              TRY A QUESTION
            </div>

            <div className={styles.quickGrid}>
              {QUICK_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  onClick={() => askQuestion(prompt)}
                  disabled={loading}
                  className={styles.quickButton}
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>

          <form className={styles.composer} onSubmit={handleSubmit}>
            <textarea
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder="Ask anything about the verified analysis…"
              rows={2}
              disabled={loading}
            />

            <button
              type="submit"
              disabled={!question.trim() || loading}
              aria-label="Ask AegisAI"
            >
              <ArrowUp size={19} />
            </button>
          </form>

          {error && (
            <div className={styles.errorMessage}>
              <XCircle size={14} />
              {error}
            </div>
          )}
        </div>
      </section>

      <footer className={styles.footer}>
        <div>
          <div className={styles.eyebrow}>AEGISAI / ANALYST</div>
          <h2>
            Evidence first.
            <br />
            Explanation second.
          </h2>
        </div>

        <a
          href={`/workspace/explore?id=${datasetId}`}
          className={styles.backButton}
        >
          <ArrowLeft size={17} />
          Back to Explore
        </a>
      </footer>
    </main>
  );
}
