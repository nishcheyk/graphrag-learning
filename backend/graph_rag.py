"""
METHOD 3 — GraphRAG
====================

How it works:
  BUILD PHASE (one time):
    1. For each document, ask LLM to extract (entity, relation, entity) triples
    2. Merge all triples into a directed knowledge graph (NetworkX)

  QUERY PHASE:
    3. Ask LLM to identify named entities in the query
    4. Find those entities as nodes in the graph (fuzzy match)
    5. TRAVERSE the graph N hops outward from those seed nodes
       — this reaches connected entities the query never mentioned
    6. Build a "subgraph context" from visited nodes + edges
    7. Send subgraph context to LLM → get answer

Key advantage over Vector RAG + Reranking:
  Vector/Rerank asks  "which chunks LOOK like my query?"
  GraphRAG asks       "which entities are CONNECTED to my query entities?"

  Example query: "Who mentored Heisenberg's teacher?"
    Vector RAG → retrieves chunks mentioning Heisenberg → misses Rutherford
    GraphRAG   → Heisenberg ← MENTORED_BY ← Bohr ← MENTORED_BY ← Rutherford
                 Traversal discovers Rutherford via 2-hop path!

  GraphRAG shines on multi-hop, relationship-chain questions.
  Vector RAG shines on direct fact lookups in a single chunk.
"""

import pickle
from pathlib import Path
import networkx as nx
from llm import call_llm, parse_json_response
GRAPH_FILE = Path(__file__).parent / "graph.pkl"


# ─── BUILD ────────────────────────────────────────────────────────────────────

def extract_triples(doc: dict) -> dict:
    """
    Ask the LLM to read one document and return entities + relationships.
    This converts unstructured text into a structured knowledge graph.
    """
    prompt = (
        f"Extract entities and relationships from this text. Return JSON only, no explanation.\n\n"
        f"Text: {doc['text']}\n\n"
        f"Return exactly this structure:\n"
        f'{{"entities": [{{"name": "...", "type": "PERSON|CONCEPT|AWARD|INSTITUTION|PLACE", "description": "one sentence"}}],'
        f'"relationships": [{{"source": "entity1", "relation": "VERB", "target": "entity2"}}]}}\n\n'
        f"Use relation verbs: WON_PRIZE, COLLABORATED_WITH, MENTORED, DEVELOPED, BORN_IN, WORKED_AT, DISCOVERED\n"
        f"Return ONLY valid JSON."
    )
    return parse_json_response(call_llm(prompt, max_tokens=1200))


def build_graph(documents: list[dict], on_progress=None) -> nx.DiGraph:
    """
    Extract triples from every document and merge into one knowledge graph.
    on_progress(idx, title) is called after each document is processed.
    """
    G = nx.DiGraph()
    for i, doc in enumerate(documents):
        if on_progress:
            on_progress(i, doc["title"])
        try:
            data = extract_triples(doc)
        except Exception as e:
            print(f"  Warning — skipping {doc['title']}: {e}")
            continue

        for ent in data.get("entities", []):
            name = ent.get("name", "").strip()
            if name and not G.has_node(name):
                G.add_node(name,
                           type=ent.get("type", "UNKNOWN"),
                           description=ent.get("description", ""))

        for rel in data.get("relationships", []):
            src = rel.get("source", "").strip()
            tgt = rel.get("target", "").strip()
            relation = rel.get("relation", "RELATED_TO").strip()
            if not src or not tgt:
                continue
            for node in (src, tgt):
                if not G.has_node(node):
                    G.add_node(node, type="UNKNOWN", description="")
            G.add_edge(src, tgt, relation=relation)

    return G


def graph_to_json(G: nx.DiGraph) -> dict:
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

def _extract_query_entities(query: str) -> list[str]:
    """Ask LLM which named entities appear in the user's question."""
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
        # fallback: return words longer than 3 chars
        return [w.strip('",[]') for w in query.split() if len(w) > 3]


def _fuzzy_match_nodes(G: nx.DiGraph, entity_names: list[str]) -> list[str]:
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


def _multi_hop_traverse(G: nx.DiGraph, seed_nodes: list[str], hops: int) -> tuple[set, list]:
    """
    Walk `hops` steps from seed_nodes in BOTH directions (follow any edge).
    Returns:
        visited   — set of all node ids reached
        edge_list — list of {source, target, relation} dicts
    """
    visited = set(seed_nodes)
    frontier = set(seed_nodes)
    edge_list = []

    for _ in range(hops):
        next_frontier: set = set()
        for node in frontier:
            # outgoing edges (node → neighbor)
            for neighbor in G.successors(node):
                edge_list.append({
                    "source": node,
                    "target": neighbor,
                    "relation": G[node][neighbor].get("relation", ""),
                })
                if neighbor not in visited:
                    next_frontier.add(neighbor)
                    visited.add(neighbor)
            # incoming edges (neighbor → node)
            for neighbor in G.predecessors(node):
                edge_list.append({
                    "source": neighbor,
                    "target": node,
                    "relation": G[neighbor][node].get("relation", ""),
                })
                if neighbor not in visited:
                    next_frontier.add(neighbor)
                    visited.add(neighbor)
        frontier = next_frontier

    return visited, edge_list


def query_graph(G: nx.DiGraph, query: str, hops: int = 2) -> dict:
    """Full GraphRAG query pipeline."""

    # Step 1 — what entities does the question mention?
    query_entities = _extract_query_entities(query)

    # Step 2 — find those entities as nodes in the graph
    seed_nodes = _fuzzy_match_nodes(G, query_entities)
    if not seed_nodes:
        return {
            "method": "GraphRAG",
            "answer": "No matching entities found in the knowledge graph for this query.",
            "query_entities": query_entities,
            "seed_nodes": [],
            "subgraph": {"nodes": [], "edges": []},
            "steps": [],
        }

    # Step 3 — traverse the graph outward from seed nodes
    visited, raw_edges = _multi_hop_traverse(G, seed_nodes, hops)

    # deduplicate edges
    seen_edges: set = set()
    unique_edges = []
    for e in raw_edges:
        key = (e["source"], e["relation"], e["target"])
        if key not in seen_edges:
            seen_edges.add(key)
            unique_edges.append(e)

    # Step 4 — build a readable subgraph context
    node_lines = [
        f"  [{G.nodes[n].get('type', '?')}] {n}: {G.nodes[n].get('description', '')}"
        for n in visited if G.has_node(n)
    ]
    edge_lines = [
        f"  {e['source']} --[{e['relation']}]--> {e['target']}"
        for e in unique_edges
    ]
    context = (
        "ENTITIES IN SUBGRAPH:\n" + "\n".join(node_lines) +
        "\n\nRELATIONSHIPS:\n" + "\n".join(edge_lines)
    )

    # Step 5 — LLM answers from the subgraph (not raw documents)
    answer = call_llm(
        f"{context}\n\n"
        f"Question: {query}\n\n"
        f"Instructions:\n"
        f"- Answer directly and confidently using the relationships above.\n"
        f"- State the connection path clearly using arrow format: A → B → C.\n"
        f"- Do NOT say 'there is no mention' — the graph relationships ARE the evidence.\n"
        f"- Be concise: 2-4 sentences max.\n"
        f"- Start with the direct answer, then briefly explain the path.",
        max_tokens=300,
    )

    # subgraph for visualization
    subgraph_nodes = [
        {"id": n, "type": G.nodes[n].get("type", "?"), "description": G.nodes[n].get("description", "")}
        for n in visited if G.has_node(n)
    ]

    # steps breakdown so the UI can show HOW GraphRAG works
    steps = [
        {"label": "1. Extract entities from query",    "detail": str(query_entities)},
        {"label": "2. Find seed nodes in graph",       "detail": str(seed_nodes)},
        {"label": f"3. Traverse {hops} hops outward", "detail": f"Reached {len(visited)} connected entities"},
        {"label": "4. Build subgraph context",         "detail": f"{len(unique_edges)} unique relationships collected"},
        {"label": "5. LLM answers from subgraph",      "detail": "LLM sees the relationship graph, not raw documents"},
    ]

    return {
        "method": "GraphRAG",
        "answer": answer,
        "query_entities": query_entities,
        "seed_nodes": seed_nodes,
        "subgraph": {"nodes": subgraph_nodes, "edges": unique_edges},
        "steps": steps,
        "how_it_retrieved": (
            f"Matched {len(seed_nodes)} seed nodes. "
            f"Traversed {hops} hops → reached {len(visited)} entities via graph relationships."
        ),
    }
