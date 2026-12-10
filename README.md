# GraphRAG Learning Project

A full-stack app that runs **three RAG methods side-by-side** so you can see exactly
how each one retrieves information — and why the answers differ on the same question.

---

## What is RAG?

**RAG (Retrieval-Augmented Generation)** means: before asking an LLM a question,
first *retrieve* relevant context from your documents, then pass that context to the
LLM so it can answer accurately instead of hallucinating.

The challenge is *how* you retrieve. This project shows three different answers to
that question.

---

## The Three Methods

### 1. Vector RAG
Splits documents into chunks → encodes each chunk as a 384-dimensional vector
(using `all-MiniLM-L6-v2`) → stores in ChromaDB → at query time, encodes the
query the same way → finds the most *similar* chunks by cosine distance.

**Wins when:** the answer lives in one chunk and the query phrasing is close to
the document text.

**Fails when:** the answer spans multiple documents, or the query uses different
words than the document ("electronic payments" vs "PayPal").

---

### 2. Vector RAG + Reranking
Does the same vector search but casts a wider net (top-6 instead of top-4),
then asks the LLM to *score each chunk 1–10* for relevance to the question.
Re-orders by LLM score, keeps the top 3.

**Wins when:** the right chunk exists but ranked low because of vocabulary
mismatch — the LLM re-scorer understands semantic meaning, not just word overlap.

**Fails when:** the right chunk was never retrieved at all (reranking can only
re-order what's already in the candidate set).

---

### 3. GraphRAG
Builds a **knowledge graph** from the documents (entities + relationships as
triples). At query time:
1. Extracts named entities from the question
2. Finds those entities as seed nodes in the graph
3. Traverses N hops outward following relationship edges
4. Builds a subgraph context from all discovered nodes
5. Answers from the subgraph — not raw document chunks

**Wins when:** the answer requires crossing relationship edges across documents
(multi-hop questions). No single chunk contains the full answer.

**Classic example:**
```
Query: "How is PayPal connected to OpenAI?"

Vector RAG → searches for chunks about PayPal → finds nothing about OpenAI
             in the same chunk → "There is no mention of PayPal"

GraphRAG   → PayPal --[CO_FOUNDED_BY]--> Elon Musk
             Elon Musk --[CO_FOUNDED]--> OpenAI
             2-hop traversal finds the connection → correct answer
```

---

## What You Learn

| Concept | Where you see it |
|---|---|
| Chunk-based retrieval | Vector RAG pipeline in Compare tab |
| Cosine similarity scoring | Score bars in the pipeline view |
| Why vocabulary mismatch fails | Query group "Rerank wins, Vector misses" |
| LLM-as-reranker | Before/after score bars in Rerank pipeline |
| Entity extraction from text | GraphRAG step 1 — extracted entity chips |
| Knowledge graph construction | Graph tab — force-directed node/edge canvas |
| Multi-hop traversal | GraphRAG step 3 — edge list showing path taken |
| Seed nodes vs discovered nodes | "seed" badge on node chips |
| Why GraphRAG wins on relationship questions | Side-by-side final answers |

---

## Project Structure

```
graphrag_project/
│
├── backend/                    # FastAPI — all 3 RAG methods
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── .env.example            # copy to .env and configure
│   ├── config.py               # reads .env, validates, exposes constants
│   ├── llm.py                  # Ollama caller with error handling
│   ├── embeddings.py           # sentence-transformers + ChromaDB helpers
│   ├── vector_rag.py           # Method 1
│   ├── rerank_rag.py           # Method 2
│   ├── graph_rag.py            # Method 3 — NetworkX knowledge graph
│   ├── documents.py            # 8 tech-industry sample documents
│   └── main.py                 # FastAPI routes + SSE graph build stream
│
├── frontend/                   # React + Vite + TypeScript
│   ├── Dockerfile
│   ├── nginx.conf              # SPA routing + /api proxy
│   ├── .env                    # VITE_API_URL for local dev
│   └── src/
│       ├── api.ts              # typed fetch wrappers + EventSource for SSE
│       ├── App.tsx             # tab routing + shared state
│       ├── App.css             # light theme
│       └── components/
│           ├── DocumentsTab.tsx   # doc grid + build button + sample queries
│           ├── GraphTab.tsx       # force-directed graph canvas (pure canvas)
│           └── CompareTab.tsx     # 3-column pipeline + side-by-side answers
│
└── docker/
    └── docker-compose.yml      # ollama + backend + frontend
```

---

## Local Setup

### Prerequisites
- Python 3.11+
- Node 20+
- [Ollama](https://ollama.com) installed and running

### 1 — Backend

```bash
cd backend

# Create and activate virtual environment
python3 -m venv ../graphrag_env
source ../graphrag_env/bin/activate   # Windows: ..\graphrag_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env if needed (defaults work for local dev)

# Pull the LLM (one-time, ~2GB)
ollama pull llama3.2

# Start
uvicorn main:app --reload
# API running at http://localhost:8000
```

### 2 — Frontend

```bash
cd frontend
npm install
npm run dev
# App running at http://localhost:5173
```

### 3 — Use the app

1. Open `http://localhost:5173`
2. **Documents tab** → click **Build Graph** — watch it process each document
3. **Graph tab** → explore the knowledge graph (drag nodes, see relationships)
4. **Compare tab** → pick a query category and run all 3 methods

---

## Docker Deployment

```bash
# From project root

# Build and start all 3 services
docker compose -f docker/docker-compose.yml up --build -d

# First time only — pull the LLM into the Ollama container
docker compose -f docker/docker-compose.yml exec ollama ollama pull llama3.2

# App is live at http://localhost
# API at http://localhost:8000
```

Volumes persist data between restarts:
- `ollama_data` — downloaded LLM models
- `chroma_data` — ChromaDB vector index
- `graph_data`  — built knowledge graph

---

## Tech Stack

| Layer | Technology | Why |
|---|---|---|
| LLM | Ollama + llama3.2 | Free, local, no API key |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | Real semantic vectors, 80MB, runs on CPU |
| Vector store | ChromaDB | Persistent, embedded, no separate server |
| Knowledge graph | NetworkX | In-memory directed graph, perfect for ~30 nodes |
| Backend | FastAPI + SSE | Async, type-safe, streaming graph build progress |
| Frontend | React + Vite + TypeScript | Fast, type-safe, no framework overhead |
| Serving | nginx | SPA routing + /api reverse proxy |

---

## Sample Queries by Method

**Vector RAG wins** — direct fact, one chunk has the answer:
- "Who is the CEO of OpenAI?"
- "When was ChatGPT launched and how fast did it grow?"

**Rerank wins, Vector misses** — paraphrase or indirect phrasing:
- "Which AI lab was started by people who left OpenAI over safety concerns?"
- "Who paid students to drop out of college and build companies?"

**Only GraphRAG finds it** — multi-hop relationship chain:
- "How is PayPal connected to OpenAI?"
- "Which company connects Mustafa Suleyman to Microsoft?"
- "How are LinkedIn and OpenAI connected through the same person?"
