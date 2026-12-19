"use client";

import { useEffect, useState } from "react";

interface Citation {
  document_id: string;
  document_title: string;
  section?: string | null;
  chunk_id: string;
}

interface Exchange {
  question: string;
  role: string;
  answer: string;
  evidence_status: string;
  authorized_chunk_count: number;
  citations: Citation[];
  latency_ms: number;
}

interface HealthState {
  status: string;
  llm_model?: string;
  embedding_model?: string;
  detail?: string;
}

const SAMPLE_QUESTIONS = [
  "What is the current brake pad reorder point?",
  "What does alert code CHG-ERR-17 mean?",
  "Who approves restricted information security exceptions?",
  "How many days do monthly subscribers have to request a refund?",
];

export default function HomePage() {
  const [roles, setRoles] = useState<string[]>(["SUPPORT_AGENT", "PROCUREMENT_OFFICER", "SYS_ADMIN"]);
  const [role, setRole] = useState("PROCUREMENT_OFFICER");
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthState | null>(null);
  const [exchanges, setExchanges] = useState<Exchange[]>([]);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then((d) => setHealth(d))
      .catch(() => setHealth({ status: "unreachable" }));

    fetch("/api/roles")
      .then((r) => r.json())
      .then((d) => {
        if (Array.isArray(d.available_roles) && d.available_roles.length > 0) {
          setRoles(d.available_roles);
          if (!d.available_roles.includes(role)) {
            setRole(d.available_roles[0]);
          }
        }
      })
      .catch(() => {});
  }, []);

  async function ask(customQuestion?: string) {
    const q = (customQuestion ?? question).trim();
    if (!q || loading) return;

    setLoading(true);
    setError(null);

    const history = exchanges.slice(-2).flatMap((ex) => [
      { role: "user", content: ex.question },
      { role: "assistant", content: ex.answer },
    ]);

    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          role,
          top_k: 5,
          conversation_history: history,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data.detail || `Request failed (${res.status})`);
        return;
      }

      setExchanges((prev) => [
        {
          question: q,
          role: data.role || role,
          answer: data.answer || "",
          evidence_status: data.evidence_status || "UNKNOWN",
          authorized_chunk_count: Number(data.authorized_chunk_count ?? 0),
          citations: Array.isArray(data.citations) ? data.citations : [],
          latency_ms: Number(data.latency_ms ?? 0),
        },
        ...prev,
      ]);
      if (!customQuestion) setQuestion("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Network error");
    } finally {
      setLoading(false);
    }
  }

  const isHealthy = health?.status === "ok";

  return (
    <main className="shell">
      <header className="topbar">
        <div className="brand">
          <h1>Meridian Enterprise RAG</h1>
          <p>RBAC-enforced hybrid search · Groq + Gemini embeddings</p>
        </div>
        <div className="status-pill" title={health?.detail || ""}>
          <span className={`dot ${isHealthy ? "ok" : health ? "err" : ""}`} />
          {isHealthy
            ? `${health.llm_model} · ${health.embedding_model}`
            : health?.status === "unconfigured"
              ? "API URL pending"
              : health
                ? "API offline / waking"
                : "Checking API..."}
        </div>
      </header>

      <section className="controls">
        <div className="field">
          <label htmlFor="role-select">Demo RBAC Role (signed server-side via HS256 JWT)</label>
          <select
            id="role-select"
            value={role}
            onChange={(e) => setRole(e.target.value)}
            disabled={loading}
          >
            {roles.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
        </div>
        <button
          className="btn btn-ghost"
          type="button"
          onClick={() => {
            setExchanges([]);
            setError(null);
          }}
          disabled={loading || exchanges.length === 0}
        >
          Clear chat
        </button>
      </section>

      <section className="composer">
        <textarea
          placeholder="Ask about Meridian policies, inventory, fleet diagnostics, billing, or access rules..."
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void ask();
            }
          }}
          disabled={loading}
        />
        <div className="composer-footer">
          <span style={{ fontSize: "0.78rem", color: "var(--ink-muted)" }}>
            Enter to send · Shift+Enter for new line
          </span>
          <button
            className="btn btn-primary"
            type="button"
            onClick={() => void ask()}
            disabled={loading || !question.trim()}
          >
            {loading ? "Retrieving & answering..." : "Ask Meridian"}
          </button>
        </div>
      </section>

      <div className="chips">
        {SAMPLE_QUESTIONS.map((sq) => (
          <button
            key={sq}
            className="chip"
            type="button"
            disabled={loading}
            onClick={() => {
              setQuestion(sq);
              void ask(sq);
            }}
          >
            {sq}
          </button>
        ))}
      </div>

      {error && <div className="error-box">{error}</div>}

      <section className="thread">
        {exchanges.length === 0 ? (
          <div className="empty">
            Pick a role above and ask a question to test RBAC-filtered hybrid retrieval and grounded citations.
          </div>
        ) : (
          exchanges.map((ex, idx) => {
            const grounded = ex.evidence_status === "GROUNDED";
            return (
              <article key={`${idx}-${ex.question.slice(0, 12)}`} className="card">
                <div className="q-header">
                  <div className="q-text">{ex.question}</div>
                  <span className="badge">{ex.role}</span>
                </div>
                <div className="answer-body">{ex.answer}</div>
                {ex.citations.length > 0 && (
                  <div className="citations">
                    {ex.citations.map((c) => (
                      <span key={c.chunk_id} className="cite" title={c.document_title}>
                        {c.document_id}
                        {c.section ? ` · ${c.section}` : ""}
                      </span>
                    ))}
                  </div>
                )}
                <div className="meta-row">
                  <span className={`badge ${grounded ? "grounded" : "insufficient"}`}>
                    {ex.evidence_status}
                  </span>
                  <span className="badge">{ex.authorized_chunk_count} authorized chunks</span>
                  <span className="badge">{Math.round(ex.latency_ms)} ms</span>
                </div>
              </article>
            );
          })
        )}
      </section>
    </main>
  );
}
