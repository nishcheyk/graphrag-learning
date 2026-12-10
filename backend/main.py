"""
FastAPI backend — exposes all 3 RAG methods over HTTP.

Endpoints:
  GET  /api/docs              — list all 5 documents
  GET  /api/graph/status      — idle | building | ready + node/edge counts
  GET  /api/graph             — full graph JSON (nodes + edges)
  GET  /api/graph/build       — SSE stream: build graph doc-by-doc
  POST /api/query/compare     — run all 3 methods, return side-by-side results

Start:
  cd backend
  source ../../graphrag_env/bin/activate
  uvicorn main:app --reload
"""

import asyncio
import pickle
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from documents import DOCUMENTS
from vector_rag import VectorRAG
from rerank_rag import RerankRAG
from graph_rag import build_graph, graph_to_json, query_graph
from neo4j_graph import (
    build_neo4j_graph,
    neo4j_graph_counts,
    neo4j_graph_to_json,
    query_neo4j_graph,
)
from config import CORS_ORIGINS, GRAPH_BACKEND

app = FastAPI(title="GraphRAG API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

GRAPH_FILE = Path(__file__).parent / "graph.pkl"

# ── in-memory singletons ───────────────────────────────────────────────────────
_graph = None
_vector_rag: Optional[VectorRAG] = None
_rerank_rag: Optional[RerankRAG] = None
_status = {
    "state": "idle",   # idle | building | ready
    "done": 0,
    "total": len(DOCUMENTS),
    "current": "",
}


def _load_from_disk():
    """Load previously built graph (NetworkX pickle or Neo4j AuraDB) on startup."""
    global _graph, _vector_rag, _rerank_rag
    if GRAPH_BACKEND == "neo4j":
        try:
            counts = neo4j_graph_counts()
            if counts["nodes"] > 0:
                _graph = True  # sentinel indicating Neo4j has a built graph
                _vector_rag = VectorRAG(DOCUMENTS)
                _rerank_rag = RerankRAG(DOCUMENTS)
                _status["state"] = "ready"
                _status["done"] = len(DOCUMENTS)
        except Exception as e:
            print(f"Neo4j startup check skipped: {e}")
        return

    if GRAPH_FILE.exists():
        with open(GRAPH_FILE, "rb") as f:
            _graph = pickle.load(f)
        _vector_rag = VectorRAG(DOCUMENTS)
        _rerank_rag = RerankRAG(DOCUMENTS)
        _status["state"] = "ready"
        _status["done"] = len(DOCUMENTS)


_load_from_disk()


# ── documents ──────────────────────────────────────────────────────────────────
@app.get("/api/docs")
def get_docs():
    return DOCUMENTS


# ── graph status ───────────────────────────────────────────────────────────────
@app.get("/api/graph/status")
def get_status():
    if GRAPH_BACKEND == "neo4j":
        try:
            counts = neo4j_graph_counts()
            return {**_status, **counts}
        except Exception:
            return {**_status, "nodes": 0, "edges": 0}
    return {
        **_status,
        "nodes": _graph.number_of_nodes() if _graph else 0,
        "edges": _graph.number_of_edges() if _graph else 0,
    }


@app.get("/api/graph")
def get_graph():
    if GRAPH_BACKEND == "neo4j":
        counts = neo4j_graph_counts()
        if counts["nodes"] == 0:
            raise HTTPException(status_code=404, detail="Graph not built yet.")
        return neo4j_graph_to_json()
    if _graph is None:
        raise HTTPException(status_code=404, detail="Graph not built yet.")
    return graph_to_json(_graph)


# ── build graph via SSE ────────────────────────────────────────────────────────
@app.get("/api/graph/build")
async def build_graph_endpoint():
    """
    Streams Server-Sent Events while the graph builds doc-by-doc.
    Frontend listens with EventSource and shows a progress bar.
    """
    global _graph, _vector_rag, _rerank_rag

    async def event_stream():
        global _graph, _vector_rag, _rerank_rag

        _status.update({"state": "building", "done": 0, "current": ""})
        loop = asyncio.get_event_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def progress_callback(idx: int, title: str):
            _status.update({"done": idx + 1, "current": title})
            loop.call_soon_threadsafe(queue.put_nowait, {"idx": idx, "title": title})

        async def run_build():
            if GRAPH_BACKEND == "neo4j":
                counts = await loop.run_in_executor(
                    None, lambda: build_neo4j_graph(DOCUMENTS, progress_callback)
                )
                queue.put_nowait({"finished": True, "graph": True, "counts": counts})
            else:
                g = await loop.run_in_executor(
                    None, lambda: build_graph(DOCUMENTS, progress_callback)
                )
                queue.put_nowait({"finished": True, "graph": g})

        asyncio.create_task(run_build())

        total = len(DOCUMENTS)
        while True:
            msg = await queue.get()
            if msg.get("finished"):
                _graph = msg["graph"]
                _vector_rag = VectorRAG(DOCUMENTS)
                _rerank_rag = RerankRAG(DOCUMENTS)
                if GRAPH_BACKEND != "neo4j":
                    with open(GRAPH_FILE, "wb") as f:
                        pickle.dump(_graph, f)
                    nodes = _graph.number_of_nodes()
                    edges = _graph.number_of_edges()
                else:
                    nodes = msg["counts"]["nodes"]
                    edges = msg["counts"]["edges"]
                _status.update({"state": "ready", "done": total})
                yield f'data: {{"type":"done","nodes":{nodes},"edges":{edges}}}\n\n'
                break
            else:
                pct = int(((msg["idx"] + 1) / total) * 100)
                title = msg["title"].replace('"', "'")
                yield f'data: {{"type":"progress","idx":{msg["idx"]},"title":"{title}","pct":{pct}}}\n\n'

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── compare all 3 methods ──────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    hops: int = 2


@app.post("/api/query/compare")
def compare_methods(req: QueryRequest):
    """Run all 3 RAG methods on the same query and return results together."""
    if _graph is None or _vector_rag is None or _rerank_rag is None:
        raise HTTPException(
            status_code=400,
            detail="Graph not built yet. GET /api/graph/build first.",
        )
    graph_result = (
        query_neo4j_graph(req.query, hops=req.hops)
        if GRAPH_BACKEND == "neo4j"
        else query_graph(_graph, req.query, hops=req.hops)
    )
    return {
        "query": req.query,
        "vector": _vector_rag.answer(req.query),
        "rerank": _rerank_rag.answer(req.query),
        "graph":  graph_result,
    }
