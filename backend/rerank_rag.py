"""
METHOD 2 — Vector RAG + Reranking  (production: sentence-transformers + ChromaDB)
===================================================================================

Pipeline:
  1-3. Same as Vector RAG: embed → ChromaDB cosine search → top-6 candidates
  4.   RERANK: LLM scores each candidate 1-10 for relevance
       (production alternative: BGE-reranker or Cohere Rerank API)
  5.   Sort by LLM score, keep top-3
  6.   Send reranked chunks to LLM → answer

Why reranking helps over vector-only:
  Vector search optimises for embedding similarity (fast, approximate).
  LLM reranker understands deeper semantics — it reads the question AND the chunk.
  So a chunk that's topically related but phrased differently can rise to the top.
"""

import chromadb
from llm import call_llm, parse_json_response
from embeddings import get_collection, build_collection, query_collection


class RerankRAG:
    def __init__(self, documents: list[dict]):
        self._documents = documents
        self._collection: chromadb.Collection = (
            get_collection() or build_collection(documents)
        )

    def rebuild(self, documents: list[dict]):
        self._documents = documents
        self._collection = build_collection(documents)

    def _llm_rerank(self, query: str, chunks: list[dict]) -> list[dict]:
        numbered = "\n\n".join(
            f"Chunk {i+1} [{c['source']}]:\n{c['text']}"
            for i, c in enumerate(chunks)
        )
        prompt = (
            f"Score each chunk for relevance to the question (1-10).\n"
            f"Return ONLY a JSON array of numbers, one per chunk. Example: [8, 3, 9, 2]\n\n"
            f"Question: {query}\n\n{numbered}\n\nJSON array:"
        )
        try:
            scores = parse_json_response(call_llm(prompt, max_tokens=60))
            if isinstance(scores, list) and len(scores) == len(chunks):
                for i, chunk in enumerate(chunks):
                    chunk["rerank_score"] = float(scores[i])
            else:
                for chunk in chunks:
                    chunk["rerank_score"] = chunk["score"]
        except Exception:
            for chunk in chunks:
                chunk["rerank_score"] = chunk["score"]
        return sorted(chunks, key=lambda c: c.get("rerank_score", 0), reverse=True)

    def answer(self, query: str, initial_k: int = 6, final_k: int = 3) -> dict:
        # Step 1 — wide vector retrieval
        initial_retrieved = query_collection(self._collection, query, top_k=initial_k)

        # Step 2 — LLM reranks candidates
        reranked = self._llm_rerank(query, [c.copy() for c in initial_retrieved])

        # Step 3 — keep top reranked
        final_chunks = reranked[:final_k]

        context = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in final_chunks)
        answer = call_llm(
            f"You are a retrieval system. Answer the question using ONLY the reranked text chunks below.\n"
            f"STRICT RULES:\n"
            f"- Do NOT use any knowledge from your training data.\n"
            f"- Do NOT infer or guess connections that are not explicitly stated in the chunks.\n"
            f"- If the chunks do not contain enough information to answer, reply exactly: "
            f"\"The retrieved documents do not contain enough information to answer this question.\"\n\n"
            f"TEXT CHUNKS:\n{context}\n\n"
            f"Question: {query}"
        )

        return {
            "method": "Reranking",
            "answer": answer,
            "initial_retrieved": initial_retrieved,
            "reranked_chunks": reranked,
            "final_chunks": final_chunks,
            "how_it_retrieved": (
                f"Semantic search retrieved top {initial_k} candidates. "
                f"LLM reranker re-scored them. Top {final_k} used for answer."
            ),
        }
