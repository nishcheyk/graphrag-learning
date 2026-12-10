"""
Real semantic embeddings + ChromaDB vector store.

Production upgrade from bag-of-words TF-IDF:
  - fastembed: encodes text as dense 384-dim vectors via ONNX (no PyTorch)
    (all-MiniLM-L6-v2: fast, ~30MB on disk, runs fully local, no API key)
  - ChromaDB: persistent vector store with cosine similarity search
    (embedded — no separate server, just a local folder)

Why this matters vs TF-IDF:
  TF-IDF: "PayPal" vs "electronic payment platform" → score = 0 (no word overlap)
  MiniLM:  same pair → score ~0.72 (understands they mean the same thing)
"""

from __future__ import annotations
from pathlib import Path
import chromadb
from chromadb.config import Settings
from fastembed import TextEmbedding
from config import EMBED_MODEL, CHROMA_PATH

# Singleton — load model once, reuse across requests
_model: TextEmbedding | None = None
_client: chromadb.ClientAPI | None = None


def get_model() -> TextEmbedding:
    global _model
    if _model is None:
        model_name = EMBED_MODEL if "/" in EMBED_MODEL else f"sentence-transformers/{EMBED_MODEL}"
        print(f"[embeddings] loading {model_name} …")
        _model = TextEmbedding(model_name=model_name)
        print("[embeddings] model ready")
    return _model


def get_chroma() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        Path(CHROMA_PATH).mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(
            path=CHROMA_PATH,
            settings=Settings(anonymized_telemetry=False),
        )
    return _client


def embed(texts: list[str]) -> list[list[float]]:
    """Return L2-normalised embeddings for a list of texts."""
    model = get_model()
    return [vec.tolist() for vec in model.embed(texts)]


def make_chunks(documents: list[dict], chunk_size: int = 3) -> list[dict]:
    chunks = []
    for doc in documents:
        sentences = [s.strip() for s in doc["text"].split(".") if s.strip()]
        for i in range(0, len(sentences), chunk_size):
            text = ". ".join(sentences[i: i + chunk_size]) + "."
            chunks.append({"id": f"{doc['id']}_c{i}", "text": text, "source": doc["title"]})
    return chunks


def build_collection(documents: list[dict], collection_name: str = "graphrag") -> chromadb.Collection:
    """
    Build (or rebuild) a ChromaDB collection from documents.
    Chunks → embed → store with metadata.
    """
    client = get_chroma()

    # drop + recreate so rebuilding is idempotent
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    chunks = make_chunks(documents)
    texts  = [c["text"]   for c in chunks]
    ids    = [c["id"]     for c in chunks]
    metas  = [{"source": c["source"], "text": c["text"]} for c in chunks]
    vecs   = embed(texts)

    collection.add(documents=texts, embeddings=vecs, ids=ids, metadatas=metas)
    print(f"[embeddings] indexed {len(chunks)} chunks into '{collection_name}'")
    return collection


def get_collection(collection_name: str = "graphrag") -> chromadb.Collection | None:
    try:
        return get_chroma().get_collection(collection_name)
    except Exception:
        return None


def query_collection(
    collection: chromadb.Collection,
    query: str,
    top_k: int = 6,
) -> list[dict]:
    """
    Semantic search: embed query → cosine similarity → return top_k chunks.
    Score is 1 - cosine_distance (higher = more similar).
    """
    q_vec = embed([query])[0]
    results = collection.query(
        query_embeddings=[q_vec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    chunks = []
    for i in range(len(results["ids"][0])):
        dist  = results["distances"][0][i]   # cosine distance (0=identical, 2=opposite)
        score = round(1.0 - dist, 4)         # convert to similarity
        meta  = results["metadatas"][0][i]
        chunks.append({
            "source": meta["source"],
            "text":   meta["text"],
            "score":  score,
        })
    return chunks
