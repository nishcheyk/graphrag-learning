import { useState, useEffect } from "react";
import {
  fetchDocs, fetchGraphStatus, fetchGraph, buildGraph, queryCompare,
  type Doc, type GraphStatus, type GraphData, type CompareResult,
} from "./api";
import DocumentsTab from "./components/DocumentsTab";
import GraphTab from "./components/GraphTab";
import CompareTab from "./components/CompareTab";
import "./App.css";

type Tab = "docs" | "graph" | "compare";

const RECOMMENDED_QUERIES = [
  "Which company did the Tesla founder also co-found that works on AI?",
  "Who invested in OpenAI and what other AI companies did they fund?",
  "How is Sam Altman connected to Y Combinator and OpenAI?",
  "Which former OpenAI researchers left to start competing AI safety companies?",
  "How are PayPal, LinkedIn, and Inflection AI connected?",
];

export default function App() {
  const [tab, setTab]           = useState<Tab>("docs");
  const [docs, setDocs]         = useState<Doc[]>([]);
  const [status, setStatus]     = useState<GraphStatus>({ state: "idle", done: 0, total: 8, current: "", nodes: 0, edges: 0 });
  const [graph, setGraph]       = useState<GraphData | null>(null);
  const [building, setBuilding] = useState(false);
  const [buildPct, setBuildPct] = useState(0);
  const [buildCurrent, setBuildCurrent] = useState("");
  const [query, setQuery]       = useState("");
  const [result, setResult]     = useState<CompareResult | null>(null);
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState("");

  useEffect(() => {
    fetchDocs().then(setDocs);
    fetchGraphStatus().then(s => {
      setStatus(s);
      if (s.state === "ready") fetchGraph().then(setGraph);
    });
  }, []);

  async function handleBuild() {
    setBuilding(true); setBuildPct(0); setBuildCurrent(""); setError("");
    try {
      await buildGraph((pct, title) => { setBuildPct(pct); setBuildCurrent(title); });
      const s = await fetchGraphStatus();
      setStatus(s);
      const g = await fetchGraph();
      setGraph(g);
      setTab("graph");
    } catch {
      setError("Build failed — check the backend is running and LLM_PROVIDER is set correctly in .env");
    } finally {
      setBuilding(false);
    }
  }

  async function handleQuery(query: string, hops: number) {
    setLoading(true); setResult(null); setError("");
    try {
      setResult(await queryCompare(query, hops));
    } catch (e) {
      const msg = (e as Error).message;
      if (msg.includes("400")) setError("Build the graph first — go to Documents tab.");
      else if (msg.includes("ollama") || msg.includes("11434")) setError("Query failed — Ollama is not running. Run: ollama serve");
      else if (msg.includes("groq") || msg.includes("401")) setError("Query failed — invalid GROQ_API_KEY. Check your .env file.");
      else if (msg.includes("429")) setError("Query failed — Groq rate limit hit. Wait a moment and retry.");
      else setError(`Query failed — ${msg || "check the backend is running"}`);
    } finally {
      setLoading(false);
    }
  }

  function handleSelectRecommendedQuery(q: string) {
    setQuery(q);
    setTab("compare");
  }

  return (
    <div className="app">
      <header>
        <h1>GraphRAG Explorer</h1>
        <p className="app-sub">Learn how Vector RAG, Reranking, and GraphRAG differ — by running all 3 on the same question</p>
      </header>

      <nav className="tabs">
        <button className={tab === "docs"    ? "tab active" : "tab"} onClick={() => setTab("docs")}>
          📄 Documents
        </button>
        <button className={tab === "graph"   ? "tab active" : "tab"} onClick={() => setTab("graph")}>
          🕸️ Knowledge Graph
          {status.state === "ready" && <span className="tab-badge">{status.nodes}n</span>}
        </button>
        <button className={tab === "compare" ? "tab active" : "tab"} onClick={() => setTab("compare")}>
          ⚖️ Compare Methods
        </button>
      </nav>

      {tab === "docs"    && (
        <DocumentsTab
          docs={docs}
          status={status}
          building={building}
          buildPct={buildPct}
          buildCurrent={buildCurrent}
          onBuild={handleBuild}
          recommendedQueries={RECOMMENDED_QUERIES}
          onSelectQuery={handleSelectRecommendedQuery}
        />
      )}
      {tab === "graph"   && <GraphTab graph={graph} />}
      {tab === "compare" && (
        <CompareTab
          onQuery={handleQuery}
          loading={loading}
          result={result}
          error={error}
          recommendedQueries={RECOMMENDED_QUERIES}
          query={query}
          onQueryChange={setQuery}
        />
      )}
    </div>
  );
}
