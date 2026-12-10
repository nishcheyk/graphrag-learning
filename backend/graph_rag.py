"""
METHOD 3 — Optimized GraphRAG
=============================

Implements 5 production GraphRAG optimizations:
  1. Semantic Seed Matching     — fastembed cosine similarity on node names + descriptions (0 LLM tokens)
  2. Personalized PageRank      — ranks traversed edges by PPR relevance to prune hub noise
  3. Hybrid Source Grounding    — attaches source document text from traversed edges to stop hallucinations
  4. Community Summaries        — Louvain communities + summaries for Global Search ("main themes/trends")
  5. SHA-256 Extraction Caching — caches per-document LLM triples in graph_cache.json for instant rebuilds
"""

import hashlib
import json
from pathlib import Path
import networkx as nx
import numpy as np

from documents import DOCUMENTS
from embeddings import embed
from llm import call_llm, parse_json_response

GRAPH_FILE = Path(__file__).parent / "graph.pkl"
CACHE_FILE = Path(__file__).parent / "graph_cache.json"

_DOC_BY_ID = {d["id"]: d for d in DOCUMENTS}
_GLOBAL_TRIGGERS = (
    "overall", "main theme", "themes", "trends", "summarize",
    "summary", "across all", "overview", "big picture",
)


# ─── BUILD + CACHE ────────────────────────────────────────────────────────────

def _doc_hash(doc: dict) -> str:
    return hashlib.sha256(doc["text"].encode("utf-8")).hexdigest()[:16]


def _load_cache() -> dict:
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def extract_triples(doc: dict) -> dict:
    """
    Ask the LLM to read one document and return entities + relationships.
    Uses JSON mode to guarantee valid structured output.
    """
    prompt = (
        f"Extract the key entities and relationships from this text. Return JSON only, no explanation.\n\n"
        f"Text: {doc['text']}\n\n"
        f"Return exactly this structure:\n"
        f'{{"entities": [{{"name": "...", "type": "PERSON|COMPANY|PRODUCT|CONCEPT|PLACE", "description": "short 5-8 word summary"}}],'
        f'"relationships": [{{"source": "entity1", "relation": "VERB", "target": "entity2"}}]}}\n\n'
        f"Use consistent canonical names (e.g. 'Elon Musk', not 'Musk').\n"
        f"Use relation verbs: FOUNDED, CO_FOUNDED, INVESTED_IN, ACQUIRED, WORKED_AT, CEO_OF, DEVELOPED, LEFT\n"
        f"Return ONLY valid JSON."
    )
    return parse_json_response(call_llm(prompt, max_tokens=2000, json_mode=True))


def _resolve_node_name(G: nx.MultiDiGraph, name: str) -> str:
    """Case-insensitive lookup so 'openai' and 'OpenAI' merge into one node."""
    name_clean = name.strip()
    if G.has_node(name_clean):
        return name_clean
    name_lower = name_clean.lower()
    for existing in G.nodes():
        if existing.lower() == name_lower:
            return existing
    return name_clean


def _build_node_embeddings(G: nx.MultiDiGraph) -> None:
    """Precompute L2-normalized embeddings for every node (name + description)."""
    nodes = list(G.nodes())
    if not nodes:
        G.graph["node_names"] = []
        G.graph["node_vectors"] = []
        return
    texts = [
        f"{n}: {G.nodes[n].get('description', '')}" if G.nodes[n].get("description") else n
        for n in nodes
    ]
    G.graph["node_names"] = nodes
    G.graph["node_vectors"] = embed(texts)


def _build_communities(G: nx.MultiDiGraph) -> None:
    """Detect Louvain communities and store concise summaries for Global Search."""
    if G.number_of_nodes() == 0:
        G.graph["communities"] = []
        return
    undirected = G.to_undirected()
    communities = list(nx.community.louvain_communities(undirected, seed=42))
    # Sort largest communities first, keep top 6
    communities.sort(key=len, reverse=True)
    summaries = []
    for idx, comm in enumerate(communities[:6]):
        members = sorted(comm)
        # Collect key internal edges for this community
        sub = G.subgraph(members)
        rel_lines = [
            f"{u} --[{d.get('relation', '')}]--> {v}"
            for u, v, d in list(sub.edges(data=True))[:12]
        ]
        summary_text = (
            f"Community {idx + 1} ({len(members)} entities: {', '.join(members[:8])}): "
            + ("; ".join(rel_lines) if rel_lines else "isolated entities")
        )
        summaries.append({"id": idx + 1, "nodes": members, "summary": summary_text})
    G.graph["communities"] = summaries


def build_graph(documents: list[dict], on_progress=None) -> nx.MultiDiGraph:
    """
    Extract triples from every document (with SHA-256 caching), merge into MultiDiGraph,
    precompute node embeddings for semantic seed matching, and build Louvain communities.
    """
    G = nx.MultiDiGraph()
    cache = _load_cache()
    cache_updated = False

    for i, doc in enumerate(documents):
        if on_progress:
            on_progress(i, doc["title"])

        h = _doc_hash(doc)
        cached = cache.get(doc["id"])
        if cached and cached.get("hash") == h:
            data = cached["data"]
        else:
            try:
                data = extract_triples(doc)
                cache[doc["id"]] = {"hash": h, "data": data}
                cache_updated = True
            except Exception as e:
                print(f"  Warning — skipping {doc['title']}: {e}")
                continue

        for ent in data.get("entities", []):
            raw_name = ent.get("name", "").strip()
            if not raw_name:
                continue
            name = _resolve_node_name(G, raw_name)
            ent_type = ent.get("type", "UNKNOWN")
            ent_desc = ent.get("description", "")
            if not G.has_node(name):
                G.add_node(name, type=ent_type, description=ent_desc)
            else:
                if G.nodes[name].get("type") == "UNKNOWN" and ent_type != "UNKNOWN":
                    G.nodes[name]["type"] = ent_type
                if not G.nodes[name].get("description") and ent_desc:
                    G.nodes[name]["description"] = ent_desc

        for rel in data.get("relationships", []):
            raw_src = rel.get("source", "").strip()
            raw_tgt = rel.get("target", "").strip()
            relation = rel.get("relation", "RELATED_TO").strip().upper()
            if not raw_src or not raw_tgt:
                continue
            src = _resolve_node_name(G, raw_src)
            tgt = _resolve_node_name(G, raw_tgt)
            for node in (src, tgt):
                if not G.has_node(node):
                    G.add_node(node, type="UNKNOWN", description="")
            existing_rels = {
                d.get("relation") for d in (G.get_edge_data(src, tgt) or {}).values()
            }
            if relation not in existing_rels:
                G.add_edge(src, tgt, relation=relation, doc_id=doc["id"])

    if cache_updated:
        _save_cache(cache)

    _build_node_embeddings(G)
    _build_communities(G)
    return G


def graph_to_json(G: nx.MultiDiGraph) -> dict:
    return {
        "nodes": [
            {"id": n, "type": d.get("type", "?"), "description": d.get("description", "")}
            for n, d in G.nodes(data=True)
        ],
        "edges": [
            {"source": u, "target": v, "relation": d.get("relation", "")}
            for u, v, d in G.edges(data=True)
        ],
    }


# ─── QUERY ────────────────────────────────────────────────────────────────────

def _extract_query_entities(G: nx.MultiDiGraph, query: str) -> list[str]:
    """
    Fast path: match known graph nodes directly in the query (0 LLM tokens).
    Fallback to LLM extraction only if no graph node appears directly.
    """
    q_lower = query.lower()
    direct_hits = [
        node for node in G.nodes()
        if len(node) > 2 and node.lower() in q_lower
    ]
    if direct_hits:
        return sorted(direct_hits, key=len, reverse=True)

    try:
        result = parse_json_response(
            call_llm(
                f"List the named entities in this question as a JSON array of strings only.\n"
                f"Question: {query}",
                max_tokens=100,
            )
        )
        return result if isinstance(result, list) else []
    except Exception:
        return [w.strip('",[]?') for w in query.split() if len(w) > 3]


def _semantic_seed_nodes(G: nx.MultiDiGraph, query: str, top_k: int = 3, threshold: float = 0.40) -> list[str]:
    """Find seed nodes by cosine similarity against precomputed node embeddings."""
    names = G.graph.get("node_names")
    vectors = G.graph.get("node_vectors")
    if not names or not vectors:
        return []
    q_vec = np.array(embed([query])[0], dtype=np.float32)
    mat = np.array(vectors, dtype=np.float32)
    scores = mat @ q_vec  # vectors are L2-normalized
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [names[idx] for idx in top_indices if float(scores[idx]) >= threshold]


def _fuzzy_match_nodes(G: nx.MultiDiGraph, entity_names: list[str]) -> list[str]:
    """Match entity names from the query to actual nodes in the graph."""
    matched = []
    for name in entity_names:
        name_lower = name.lower()
        for node in G.nodes():
            if name_lower in node.lower() or node.lower() in name_lower:
                if node not in matched:
                    matched.append(node)
                break
    return matched


def _multi_hop_traverse(G: nx.MultiDiGraph, seed_nodes: list[str], hops: int) -> tuple[set, list]:
    """Walk `hops` steps from seed_nodes in BOTH directions."""
    visited = set(seed_nodes)
    frontier = set(seed_nodes)
    edge_list = []

    for _ in range(hops):
        next_frontier: set = set()
        for node in frontier:
            for neighbor in G.successors(node):
                for data in G[node][neighbor].values():
                    edge_list.append({
                        "source": node,
                        "target": neighbor,
                        "relation": data.get("relation", ""),
                        "doc_id": data.get("doc_id", ""),
                    })
                if neighbor not in visited:
                    next_frontier.add(neighbor)
                    visited.add(neighbor)
            for neighbor in G.predecessors(node):
                for data in G[neighbor][node].values():
                    edge_list.append({
                        "source": neighbor,
                        "target": node,
                        "relation": data.get("relation", ""),
                        "doc_id": data.get("doc_id", ""),
                    })
                if neighbor not in visited:
                    next_frontier.add(neighbor)
                    visited.add(neighbor)
        frontier = next_frontier

    return visited, edge_list


def _rank_edges_ppr(G: nx.MultiDiGraph, seed_nodes: list[str], edges: list[dict], limit: int = 25) -> list[dict]:
    """Prune hub noise by ranking traversed edges with Personalized PageRank."""
    if len(edges) <= limit:
        return edges
    undirected = G.to_undirected()
    pers = {n: 1.0 / len(seed_nodes) for n in seed_nodes if n in undirected}
    if not pers:
        return edges[:limit]
    ppr = nx.pagerank(undirected, personalization=pers)
    ranked = sorted(
        edges,
        key=lambda e: ppr.get(e["source"], 0.0) + ppr.get(e["target"], 0.0),
        reverse=True,
    )
    return ranked[:limit]


def _connecting_paths(G: nx.MultiDiGraph, seed_nodes: list[str], max_hops: int) -> tuple[list[str], set[str]]:
    """Find shortest paths between pairs of seed nodes and collect their doc_ids."""
    if len(seed_nodes) < 2:
        return [], set()
    undirected = G.to_undirected()
    paths_text: list[str] = []
    bridge_doc_ids: set[str] = set()
    for i in range(len(seed_nodes)):
        for j in range(i + 1, len(seed_nodes)):
            a, b = seed_nodes[i], seed_nodes[j]
            try:
                for path in list(nx.all_shortest_paths(undirected, a, b))[:3]:
                    if len(path) - 1 > max_hops * 2:
                        continue
                    parts = []
                    for k in range(len(path) - 1):
                        u, v = path[k], path[k + 1]
                        if G.has_edge(u, v):
                            edata = next(iter(G[u][v].values()))
                            parts.append(f"{u} --[{edata.get('relation', 'RELATED_TO')}]--> {v}")
                            if edata.get("doc_id"):
                                bridge_doc_ids.add(edata["doc_id"])
                        elif G.has_edge(v, u):
                            edata = next(iter(G[v][u].values()))
                            parts.append(f"{u} <--[{edata.get('relation', 'RELATED_TO')}]-- {v}")
                            if edata.get("doc_id"):
                                bridge_doc_ids.add(edata["doc_id"])
                    paths_text.append(" | ".join(parts))
            except nx.NetworkXNoPath:
                continue
    return paths_text, bridge_doc_ids


def _global_search(G: nx.MultiDiGraph, query: str) -> dict:
    """Answer broad dataset-wide questions using Louvain community summaries."""
    communities = G.graph.get("communities", [])
    if not communities:
        _build_communities(G)
        communities = G.graph.get("communities", [])

    comm_text = "\n".join(f"- {c['summary']}" for c in communities)
    answer = call_llm(
        f"COMMUNITY SUMMARIES ACROSS KNOWLEDGE GRAPH:\n{comm_text}\n\n"
        f"Question: {query}\n\n"
        f"Synthesize a concise 2-4 sentence answer across all communities above.",
        max_tokens=300,
    )
    return {
        "method": "GraphRAG (Global Search)",
        "answer": answer,
        "query_entities": [],
        "seed_nodes": [],
        "subgraph": {"nodes": [], "edges": []},
        "steps": [
            {"label": "1. Detect global query", "detail": "Routing to Louvain community summaries"},
            {"label": "2. Aggregate communities", "detail": f"Used {len(communities)} graph communities"},
        ],
        "how_it_retrieved": f"Global Search across {len(communities)} Louvain communities.",
    }


def query_graph(G: nx.MultiDiGraph, query: str, hops: int = 2) -> dict:
    """Full Optimized GraphRAG query pipeline (Local + Semantic + PPR + Hybrid + Global)."""
    if not isinstance(G, nx.MultiDiGraph):
        G = nx.MultiDiGraph(G)

    # Global Search shortcut for broad thematic questions
    q_lower = query.lower()
    if any(t in q_lower for t in _GLOBAL_TRIGGERS):
        return _global_search(G, query)

    # Step 1 — direct + LLM query entity extraction + semantic seed fallback
    query_entities = _extract_query_entities(G, query)
    seed_nodes = _fuzzy_match_nodes(G, query_entities)

    if len(seed_nodes) < 2:
        for s_node in _semantic_seed_nodes(G, query, top_k=3):
            if s_node not in seed_nodes:
                seed_nodes.append(s_node)

    if not seed_nodes:
        return _global_search(G, query)

    # Step 2 — multi-hop traversal + Personalized PageRank pruning
    visited, raw_edges = _multi_hop_traverse(G, seed_nodes, hops)

    seen_edges: set = set()
    unique_edges = []
    for e in raw_edges:
        key = (e["source"], e["relation"], e["target"])
        if key not in seen_edges:
            seen_edges.add(key)
            unique_edges.append(e)

    pruned_edges = _rank_edges_ppr(G, seed_nodes, unique_edges, limit=25)
    pruned_nodes = set(seed_nodes)
    for e in pruned_edges:
        pruned_nodes.add(e["source"])
        pruned_nodes.add(e["target"])

    # Step 3 — shortest-path bridges + hybrid source-document grounding
    bridges, bridge_doc_ids = _connecting_paths(G, seed_nodes, hops)
    evidence_doc_ids = list(bridge_doc_ids)
    for e in pruned_edges:
        did = e.get("doc_id")
        if did and did not in evidence_doc_ids:
            evidence_doc_ids.append(did)
    evidence_doc_ids = evidence_doc_ids[:3]

    bridge_block = (
        "DIRECT CONNECTING PATHS:\n" + "\n".join(f"  {p}" for p in bridges) + "\n\n"
        if bridges else ""
    )
    node_lines = [
        f"  [{G.nodes[n].get('type', '?')}] {n}"
        + (f": {G.nodes[n].get('description')}" if G.nodes[n].get("description") else "")
        for n in pruned_nodes if G.has_node(n)
    ]
    edge_lines = [
        f"  {e['source']} --[{e['relation']}]--> {e['target']}"
        for e in pruned_edges
    ]
    source_lines = [
        f"  [{_DOC_BY_ID[did]['title']}]: {_DOC_BY_ID[did]['text']}"
        for did in evidence_doc_ids if did in _DOC_BY_ID
    ]
    source_block = (
        "\n\nSOURCE EVIDENCE:\n" + "\n".join(source_lines)
        if source_lines else ""
    )
    context = (
        f"{bridge_block}"
        f"ENTITIES IN SUBGRAPH:\n" + "\n".join(node_lines) +
        "\n\nRELATIONSHIPS:\n" + "\n".join(edge_lines) +
        source_block
    )

    # Step 4 — LLM answers strictly from graph paths + source evidence
    answer = call_llm(
        f"{context}\n\n"
        f"Question: {query}\n\n"
        f"Instructions:\n"
        f"- Answer strictly using ONLY the graph paths and source evidence above.\n"
        f"- Focus on the direct connection between the entities asked about.\n"
        f"- State the connection path clearly using arrow format: A → B → C.\n"
        f"- Be concise: 2-3 sentences max.",
        max_tokens=300,
    )

    subgraph_nodes = [
        {"id": n, "type": G.nodes[n].get("type", "?"), "description": G.nodes[n].get("description", "")}
        for n in pruned_nodes if G.has_node(n)
    ]
    clean_edges = [
        {"source": e["source"], "target": e["target"], "relation": e["relation"]}
        for e in pruned_edges
    ]

    steps = [
        {"label": "1. Seed entities (exact + semantic)", "detail": str(seed_nodes)},
        {"label": f"2. Traverse {hops} hops + PPR prune", "detail": f"Kept top {len(clean_edges)}/{len(unique_edges)} edges across {len(pruned_nodes)} entities"},
        {"label": "3. Shortest-path + source grounding", "detail": f"{len(bridges)} direct paths · {len(evidence_doc_ids)} source docs"},
        {"label": "4. LLM answers from hybrid context",  "detail": "Graph paths + verified source text"},
    ]

    return {
        "method": "GraphRAG",
        "answer": answer,
        "query_entities": query_entities,
        "seed_nodes": seed_nodes,
        "subgraph": {"nodes": subgraph_nodes, "edges": clean_edges},
        "steps": steps,
        "how_it_retrieved": (
            f"Matched {len(seed_nodes)} seeds (exact + semantic). "
            f"Traversed {hops} hops, PPR-pruned to {len(clean_edges)} edges, grounded in {len(evidence_doc_ids)} source docs."
        ),
    }
