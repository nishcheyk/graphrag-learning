// In dev: talks directly to backend on :8000
// In production (Docker): nginx proxies /api/* to the backend container
const BASE = import.meta.env.VITE_API_URL
  ? `${import.meta.env.VITE_API_URL}/api`
  : "/api";

async function get<T>(path: string): Promise<T> {
  const r = await fetch(`${BASE}${path}`);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}
async function post<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(`${BASE}${path}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export type Doc = { id: string; title: string; text: string };
export type GraphStatus = { state: "idle" | "building" | "ready"; done: number; total: number; current: string; nodes: number; edges: number };
export type GraphData = { nodes: { id: string; type: string; description: string }[]; edges: { source: string; target: string; relation: string }[] };

export type VectorResult = {
  method: string;
  answer: string;
  retrieved_chunks: { source: string; text: string; score: number }[];
  how_it_retrieved: string;
};
export type RerankResult = {
  method: string;
  answer: string;
  initial_retrieved: { source: string; text: string; score: number }[];
  reranked_chunks: { source: string; text: string; score: number; rerank_score?: number }[];
  final_chunks: { source: string; text: string; score: number; rerank_score?: number }[];
  how_it_retrieved: string;
};
export type GraphResult = {
  method: string;
  answer: string;
  query_entities: string[];
  seed_nodes: string[];
  subgraph: { nodes: { id: string; type: string; description: string }[]; edges: { source: string; target: string; relation: string }[] };
  steps: { label: string; detail: string }[];
  how_it_retrieved: string;
};
export type CompareResult = { query: string; vector: VectorResult; rerank: RerankResult; graph: GraphResult };

export const fetchDocs        = ()                        => get<Doc[]>("/docs");
export const fetchGraphStatus = ()                        => get<GraphStatus>("/graph/status");
export const fetchGraph       = ()                        => get<GraphData>("/graph");
export const queryCompare     = (query: string, hops = 2) => post<CompareResult>("/query/compare", { query, hops });

export function buildGraph(onProgress: (pct: number, title: string) => void): Promise<void> {
  return new Promise((resolve, reject) => {
    const es = new EventSource(`${BASE}/graph/build`);
    es.onmessage = (e) => {
      const msg = JSON.parse(e.data);
      if (msg.type === "done") { es.close(); resolve(); }
      else if (msg.type === "progress") onProgress(msg.pct, msg.title);
    };
    es.onerror = () => { es.close(); reject(new Error("Build stream failed")); };
  });
}
