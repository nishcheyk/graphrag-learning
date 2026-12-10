import { useState } from "react";
import type { CompareResult } from "../api";

const NODE_COLOR: Record<string, string> = {
  PERSON: "#818cf8", COMPANY: "#38bdf8", PRODUCT: "#34d399",
  CONCEPT: "#fb923c", PLACE: "#f472b6", UNKNOWN: "#64748b",
};

const METHODS = [
  { key: "vector", label: "Vector RAG",       sub: "Chunk similarity search",     accent: "#38bdf8" },
  { key: "rerank", label: "Vector + Rerank",  sub: "Wide net → LLM re-scoring",   accent: "#fb923c" },
  { key: "graph",  label: "GraphRAG",         sub: "Entity graph traversal",      accent: "#818cf8" },
];

/* ── Categorised example queries ───────────────────────────────────────────────
   VECTOR wins   – answer lives verbatim in one chunk, keywords match the query
   RERANK wins   – right chunk exists but query phrasing doesn't match keywords;
                   LLM re-scorer rescues it
   GRAPH wins    – answer requires crossing 2+ relationship edges;
                   no single chunk contains both facts
──────────────────────────────────────────────────────────────────────────────── */
const QUERY_GROUPS = [
  {
    label: "Vector RAG wins",
    color: "#38bdf8",
    desc: "Direct fact — answer is in one chunk, query keywords match",
    questions: [
      "Who is the CEO of OpenAI?",
      "When was ChatGPT launched and how fast did it grow?",
      "What did DeepMind's AlphaFold solve?",
    ],
  },
  {
    label: "Rerank wins, Vector misses",
    color: "#fb923c",
    desc: "Paraphrase or indirect phrasing — LLM re-scorer finds the right chunk",
    questions: [
      "Which AI lab was started by people who left OpenAI over safety concerns?",
      "What search engine company integrated a large language model into its product?",
      "Who paid students to drop out of college and build companies?",
    ],
  },
  {
    label: "Only GraphRAG finds it",
    color: "#818cf8",
    desc: "Cross-document multi-hop — the two entities never appear in the same chunk",
    questions: [
      "What connects Palantir to ChatGPT?",
      "How is LinkedIn connected to Grok?",
      "How is AlphaFold connected to Palantir?",
    ],
  },
];

interface Props {
  onQuery: (q: string, hops: number) => void;
  loading: boolean;
  result: CompareResult | null;
  error: string;
  query: string;
  onQueryChange: (q: string) => void;
  recommendedQueries?: string[];
}

export default function CompareTab({ onQuery, loading, result, error, query, onQueryChange }: Props) {
  const [hops, setHops] = useState(5);

  return (
    <div className="vp-wrap">
      <div className="vp-header">
        <div className="vp-title-row">
          <span className="vp-title">Compare All 3 Methods</span>
          <span className="vp-badge">3 pipelines · side-by-side</span>
        </div>
        <p className="vp-sub">Same question — see exactly how Vector, Rerank and GraphRAG retrieve differently</p>
      </div>

      {/* Query bar */}
      <div className="vp-query-wrap">
        <div className="vp-query-row">
          <input
            className="vp-input"
            value={query}
            placeholder="Type a question or pick one below…"
            onChange={e => onQueryChange(e.target.value)}
            onKeyDown={e => e.key === "Enter" && query.trim() && onQuery(query, hops)}
          />
          <div className="hops-group" title="GraphRAG traversal depth">
            <span className="hops-label">Hops</span>
            {[2, 3, 4, 5].map(h => (
              <button
                key={h}
                className={`hops-btn${hops === h ? " hops-btn--active" : ""}`}
                onClick={() => setHops(h)}
              >{h}</button>
            ))}
          </div>
          <button className="vp-btn" disabled={loading || !query.trim()} onClick={() => onQuery(query, hops)}>
            {loading ? <><span className="vp-spinner" /> Running…</> : "Compare"}
          </button>
        </div>

        {/* Categorised sample questions */}
        <div className="vp-groups">
          {QUERY_GROUPS.map(g => (
            <div key={g.label} className="vp-group">
              <div className="vp-group-label" style={{ color: g.color }}>
                <span className="vp-group-dot" style={{ background: g.color }} />
                {g.label}
                <span className="vp-group-desc">{g.desc}</span>
              </div>
              <div className="vp-group-btns">
                {g.questions.map(q => (
                  <button key={q} className="vp-sample" style={{ borderColor: g.color + "44", color: g.color + "cc" }}
                    onClick={() => onQueryChange(q)}>{q}</button>
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>

      {error && <div className="vp-error">{error}</div>}

      {loading && (
        <div className="vp-loading">
          <div className="vp-dots"><span /><span /><span /></div>
          <p>Running all 3 retrieval pipelines…</p>
        </div>
      )}

      {result && <Results result={result} hops={hops} />}
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════════════════════════
   Results
═══════════════════════════════════════════════════════════════════════════════ */
function Results({ result, hops }: { result: CompareResult; hops: number }) {
  const answers = [result.vector.answer, result.rerank.answer, result.graph.answer];

  return (
    <div className="vp-results">

      {/* ── Final answers — first, most prominent ── */}
      <div>
        <div className="vp-section-label">Final Answers</div>
        <div className="vp-answers-grid">
          {METHODS.map((m, i) => (
            <div key={m.key} className={`vp-answer-card ${m.key === "graph" ? "highlight" : ""}`}
              style={{ borderTopColor: m.accent }}>
              <div className="vp-answer-method" style={{ color: m.accent }}>
                <span className="vp-method-num">{["①", "②", "③"][i]}</span>
                {m.label}
                {m.key === "graph" && <span className="vp-best-badge">Best for multi-hop</span>}
              </div>
              <div className="vp-answer-text">{answers[i]}</div>
              <div className="vp-answer-sub">{m.sub}</div>
            </div>
          ))}
        </div>
      </div>

      {/* ── Pipeline breakdown ── */}
      <div>
        <div className="vp-section-label">How Each Pipeline Retrieved the Answer</div>
        <div className="vp-pipelines">

          {/* Vector RAG */}
          <PipeCol accent={METHODS[0].accent} label="① Vector RAG" sub="Bag-of-words cosine similarity">
            <Step accent={METHODS[0].accent} n={1} icon="📄" title="Chunk documents">
              <Pill color={METHODS[0].accent}>{result.vector.retrieved_chunks.length} chunks indexed</Pill>
            </Step>
            <Arrow />
            <Step accent={METHODS[0].accent} n={2} icon="📐" title="Encode → cosine similarity">
              <span className="vp-note">TF-IDF bag-of-words vs query vector</span>
            </Step>
            <Arrow />
            <Step accent={METHODS[0].accent} n={3} icon="🏆" title="Pick top-k by score">
              <div className="vp-bars">
                {result.vector.retrieved_chunks.map((c, i) => (
                  <ScoreBar key={i} label={c.source} pct={Math.min(c.score * 400, 100)} display={c.score.toFixed(3)} color={METHODS[0].accent} />
                ))}
              </div>
            </Step>
            <Arrow />
            <Step accent={METHODS[0].accent} n={4} icon="🤖" title="LLM generates answer" last />
          </PipeCol>

          {/* Reranking */}
          <PipeCol accent={METHODS[1].accent} label="② Vector + Rerank" sub="Wide retrieval → LLM rescoring">
            <Step accent={METHODS[1].accent} n={1} icon="🪣" title={`Cast wide net → ${result.rerank.initial_retrieved.length} chunks`}>
              <div className="vp-bars">
                {result.rerank.initial_retrieved.map((c, i) => (
                  <ScoreBar key={i} label={c.source} pct={Math.min(c.score * 400, 100)} display={c.score.toFixed(3)} color={METHODS[1].accent} dim />
                ))}
              </div>
            </Step>
            <Arrow />
            <Step accent={METHODS[1].accent} n={2} icon="🔁" title="LLM scores each chunk 1–10">
              <div className="vp-bars">
                {result.rerank.reranked_chunks.map((c, i) => {
                  const kept = i < result.rerank.final_chunks.length;
                  const s = c.rerank_score ?? 0;
                  return (
                    <ScoreBar key={i} label={c.source} pct={(s / 10) * 100} display={s.toFixed(1)}
                      color={METHODS[1].accent} dim={!kept}
                      badge={kept ? <span className="vp-kept">✓</span> : <span className="vp-drop">✗</span>}
                    />
                  );
                })}
              </div>
            </Step>
            <Arrow />
            <Step accent={METHODS[1].accent} n={3} icon="🤖" title={`LLM answers from top ${result.rerank.final_chunks.length}`} last />
          </PipeCol>

          {/* GraphRAG */}
          <PipeCol accent={METHODS[2].accent} label="③ GraphRAG" sub="Entity extraction → graph traversal">
            <Step accent={METHODS[2].accent} n={1} icon="🔍" title="Extract named entities from query">
              <div className="vp-tags">
                {result.graph.query_entities.map(e => <span key={e} className="vp-entity-tag">{e}</span>)}
              </div>
            </Step>
            <Arrow />
            <Step accent={METHODS[2].accent} n={2} icon="📍" title="Match to seed nodes in graph">
              <div className="vp-tags">
                {result.graph.seed_nodes.length > 0
                  ? result.graph.seed_nodes.map(n => <span key={n} className="vp-seed-tag">{n}</span>)
                  : <span className="vp-warn">⚠ No matches found</span>}
              </div>
            </Step>
            <Arrow />
            <Step accent={METHODS[2].accent} n={3} icon="🕸️" title={`Traverse ${hops}-hop${hops > 1 ? "s" : ""} through relationships`}>
              <div className="vp-edges">
                {result.graph.subgraph.edges.slice(0, 7).map((e, i) => (
                  <div key={i} className="vp-edge-row">
                    <span className={`vp-enode ${result.graph.seed_nodes.includes(e.source) ? "seed" : ""}`}>{e.source}</span>
                    <span className="vp-earrow">─</span>
                    <span className="vp-erel">{e.relation.replace(/_/g, " ")}</span>
                    <span className="vp-earrow">→</span>
                    <span className={`vp-enode ${result.graph.seed_nodes.includes(e.target) ? "seed" : ""}`}>{e.target}</span>
                  </div>
                ))}
                {result.graph.subgraph.edges.length > 7 && (
                  <span className="vp-note">+{result.graph.subgraph.edges.length - 7} more edges</span>
                )}
              </div>
              <div className="vp-pills-row" style={{ marginTop: 7 }}>
                <Pill color={METHODS[2].accent}>{result.graph.subgraph.nodes.length} entities</Pill>
                <Pill color={METHODS[2].accent}>{result.graph.subgraph.edges.length} edges</Pill>
              </div>
            </Step>
            <Arrow />
            <Step accent={METHODS[2].accent} n={4} icon="🧩" title="Build subgraph context">
              <div className="vp-node-cloud">
                {result.graph.subgraph.nodes.map(n => (
                  <span key={n.id} className="vp-node-chip"
                    style={{
                      borderColor: NODE_COLOR[n.type] ?? "#64748b",
                      background: result.graph.seed_nodes.includes(n.id) ? (NODE_COLOR[n.type] ?? "#64748b") + "20" : "transparent",
                    }}>
                    <span className="vp-ndot" style={{ background: NODE_COLOR[n.type] ?? "#64748b" }} />
                    {n.id}
                    {result.graph.seed_nodes.includes(n.id) && <span className="vp-seed-mark">seed</span>}
                  </span>
                ))}
              </div>
            </Step>
            <Arrow />
            <Step accent={METHODS[2].accent} n={5} icon="🤖" title="LLM answers from subgraph context" last />
          </PipeCol>

        </div>
      </div>
    </div>
  );
}

/* ── Sub-components ── */

function PipeCol({ accent, label, sub, children }: {
  accent: string; label: string; sub: string; children: React.ReactNode;
}) {
  return (
    <div className="vp-pipe-col">
      <div className="vp-pipe-header" style={{ borderBottomColor: accent + "44" }}>
        <span className="vp-pipe-label" style={{ color: accent }}>{label}</span>
        <span className="vp-pipe-sub">{sub}</span>
      </div>
      <div className="vp-pipe-body">{children}</div>
    </div>
  );
}

function Step({ accent, n, icon, title, children, last }: {
  accent: string; n: number; icon: string; title: string; children?: React.ReactNode; last?: boolean;
}) {
  return (
    <div className="vp-step" style={{ borderColor: accent + "33" }}>
      <div className="vp-step-head">
        <span className="vp-step-num" style={{ background: accent + "20", color: accent }}>S{n}</span>
        <span className="vp-step-icon">{icon}</span>
        <span className="vp-step-title" style={{ color: accent }}>{title}</span>
      </div>
      {children && <div className="vp-step-body">{children}</div>}
      {last && <div className="vp-step-done" style={{ color: accent + "99" }}>✓ pipeline complete</div>}
    </div>
  );
}

function Arrow() {
  return (
    <div className="vp-arrow">
      <span className="vp-arrow-line" />▼
    </div>
  );
}

function Pill({ color, children }: { color: string; children: React.ReactNode }) {
  return (
    <span className="vp-pill" style={{ color, borderColor: color + "44", background: color + "11" }}>
      {children}
    </span>
  );
}

function ScoreBar({ label, pct, display, color, dim, badge }: {
  label: string; pct: number; display: string; color: string; dim?: boolean; badge?: React.ReactNode;
}) {
  return (
    <div className={`vp-sbar-row ${dim ? "vp-dim" : ""}`}>
      <span className="vp-sbar-src">{label}</span>
      <div className="vp-sbar-track">
        <div className="vp-sbar-fill" style={{ width: `${pct}%`, background: dim ? "#334155" : color }} />
      </div>
      <span className="vp-sbar-val">{display}</span>
      {badge}
    </div>
  );
}
