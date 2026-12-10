"""
Central config — reads .env, validates, fails fast on bad config.
Supports two LLM providers:
  - ollama  (local dev, free, no key needed)
  - groq    (production on Render, free tier, needs GROQ_API_KEY)
"""
import os
import logging
from dotenv import load_dotenv

load_dotenv()

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-7s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("config")

# ── LLM provider ─────────────────────────────────────────────────────────────
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()   # "ollama" | "groq"

# Ollama (local)
OLLAMA_URL   = os.getenv("OLLAMA_URL",   "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# Groq (cloud, free tier — get key at console.groq.com)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL   = os.getenv("GROQ_MODEL",   "qwen/qwen3.8-27b")

if LLM_PROVIDER == "groq" and not GROQ_API_KEY:
    raise ValueError(
        "LLM_PROVIDER=groq but GROQ_API_KEY is not set. "
        "Get a free key at https://console.groq.com and add it to .env"
    )

# ── Embeddings ────────────────────────────────────────────────────────────────
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ── ChromaDB ──────────────────────────────────────────────────────────────────
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")

# ── CORS ──────────────────────────────────────────────────────────────────────
_raw = os.getenv("CORS_ORIGINS", "http://localhost:5173")
CORS_ORIGINS = [o.strip() for o in _raw.split(",") if o.strip()]
if not CORS_ORIGINS:
    raise ValueError("CORS_ORIGINS must have at least one value")

# ── Graph backend ─────────────────────────────────────────────────────────────
GRAPH_BACKEND  = os.getenv("GRAPH_BACKEND", "networkx").lower()   # "networkx" | "neo4j"
NEO4J_URI      = os.getenv("NEO4J_URI", "")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

if GRAPH_BACKEND == "neo4j" and (not NEO4J_URI or not NEO4J_PASSWORD):
    raise ValueError(
        "GRAPH_BACKEND=neo4j but NEO4J_URI or NEO4J_PASSWORD is not set. "
        "Create a free AuraDB at https://console.neo4j.io and add credentials to .env"
    )

# ── Server ────────────────────────────────────────────────────────────────────
PORT = int(os.getenv("PORT", "8000"))
HOST = os.getenv("HOST", "0.0.0.0")

log.info(
    "Config — provider=%s  model=%s  embed=%s  cors=%s",
    LLM_PROVIDER,
    GROQ_MODEL if LLM_PROVIDER == "groq" else OLLAMA_MODEL,
    EMBED_MODEL,
    CORS_ORIGINS,
)
