"""
METHOD 1 — Vector RAG  (production: sentence-transformers + ChromaDB)
======================================================================

Pipeline:
  1. Chunk documents (3 sentences each)
  2. Encode chunks as 384-dim dense vectors (all-MiniLM-L6-v2)
  3. Store in ChromaDB with cosine similarity index
  4. At query time: embed query → cosine search → top-k chunks
  5. Send chunks as context to LLM

Upgrade from TF-IDF:
  Before: "electronic payments" vs "PayPal" → score 0 (no word overlap)
  Now:    same pair → score ~0.72 (model understands semantic meaning)

Limitation still applies:
  Can only find chunks similar to the query.
  Cannot cross relationship edges (that's GraphRAG's job).
"""

import chromadb
from llm import call_llm
from embeddings import build_collection, get_collection, query_collection


class VectorRAG:
    def __init__(self, documents: list[dict]):
        self._documents = documents
        # Try to reuse existing collection; rebuild only if missing
        self._collection: chromadb.Collection = (
            get_collection() or build_collection(documents)
        )

    def rebuild(self, documents: list[dict]):
        """Force a fresh index (called after graph rebuild)."""
        self._documents = documents
        self._collection = build_collection(documents)

    def answer(self, query: str, top_k: int = 4) -> dict:
        retrieved = query_collection(self._collection, query, top_k=top_k)

        context = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in retrieved)
        answer = call_llm(
            f"You are a retrieval system. Answer the question using ONLY the text chunks below.\n"
            f"STRICT RULES:\n"
            f"- Do NOT use any knowledge from your training data.\n"
            f"- Do NOT infer or guess connections that are not explicitly stated in the chunks.\n"
            f"- If the chunks do not contain enough information to answer, reply exactly: "
            f"\"The retrieved documents do not contain enough information to answer this question.\"\n\n"
            f"TEXT CHUNKS:\n{context}\n\n"
            f"Question: {query}"
        )

        return {
            "method": "Vector RAG",
            "answer": answer,
            "retrieved_chunks": retrieved,
            "how_it_retrieved": (
                f"Encoded query as a 384-dim sentence embedding. "
                f"Retrieved top {top_k} chunks by cosine similarity from ChromaDB."
            ),
        }
