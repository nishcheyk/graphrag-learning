"""
Neo4j GraphRAG backend — stores and queries the Knowledge Graph in Neo4j AuraDB.

Uses Cypher queries instead of in-memory NetworkX:
  - Build:  MERGE (:Entity) nodes and [:REL] relationships
  - Query:  Find seed nodes -> variable-length path traversal (*1..hops) -> LLM answer
"""
import logging
from typing import Optional
from neo4j import GraphDatabase, Driver

from config import NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD
from graph_rag import extract_triples, _extract_query_entities
from llm import call_llm, parse_json_response

log = logging.getLogger("neo4j_graph")

_driver: Optional[Driver] = None


def get_driver() -> Driver:
    """Return a singleton Neo4j driver (manages the Bolt connection pool)."""
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
        _driver.verify_connectivity()
        log.info("Connected to Neo4j at %s", NEO4J_URI)
    return _driver


def neo4j_graph_counts() -> dict:
    """Return total Entity nodes and REL edges currently in Neo4j."""
    driver = get_driver()
    with driver.session() as session:
        nodes = session.run("MATCH (n:Entity) RETURN count(n) AS c").single()["c"]
        edges = session.run("MATCH (:Entity)-[r:REL]->(:Entity) RETURN count(r) AS c").single()["c"]
    return {"nodes": nodes, "edges": edges}


def build_neo4j_graph(documents: list[dict], on_progress=None) -> dict:
    """
    Extract triples from every document using the LLM and write them to Neo4j.
    Clears previous :Entity nodes first so rebuilds stay clean.
    """
    driver = get_driver()
    with driver.session() as session:
        session.run("MATCH (n:Entity) DETACH DELETE n")
        session.run("CREATE CONSTRAINT entity_id_unique IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE")

        for i, doc in enumerate(documents):
            if on_progress:
                on_progress(i, doc["title"])
            try:
                data = extract_triples(doc)
            except Exception as e:
                log.warning("Skipping %s: %s", doc["title"], e)
                continue

            for ent in data.get("entities", []):
                name = ent.get("name", "").strip()
                if not name:
                    continue
                session.run(
                    """
                    MERGE (n:Entity {id: $name})
                    ON CREATE SET n.type = $type, n.description = $description
                    """,
                    name=name,
                    type=ent.get("type", "UNKNOWN"),
                    description=ent.get("description", ""),
                )

            for rel in data.get("relationships", []):
                src = rel.get("source", "").strip()
                tgt = rel.get("target", "").strip()
                relation = rel.get("relation", "RELATED_TO").strip()
                if not src or not tgt:
                    continue
                session.run(
                    """
                    MERGE (a:Entity {id: $src})
                    ON CREATE SET a.type = 'UNKNOWN', a.description = ''
                    MERGE (b:Entity {id: $tgt})
                    ON CREATE SET b.type = 'UNKNOWN', b.description = ''
                    MERGE (a)-[r:REL {relation: $relation}]->(b)
                    """,
                    src=src,
                    tgt=tgt,
                    relation=relation,
                )

    return neo4j_graph_counts()


def neo4j_graph_to_json() -> dict:
    """Export all :Entity nodes and :REL edges from Neo4j for the frontend canvas."""
    driver = get_driver()
    with driver.session() as session:
        node_rows = session.run(
            "MATCH (n:Entity) RETURN n.id AS id, coalesce(n.type, '?') AS type, coalesce(n.description, '') AS description"
        )
        nodes = [dict(r) for r in node_rows]

        edge_rows = session.run(
            "MATCH (a:Entity)-[r:REL]->(b:Entity) RETURN a.id AS source, b.id AS target, coalesce(r.relation, '') AS relation"
        )
        edges = [dict(r) for r in edge_rows]

    return {"nodes": nodes, "edges": edges}


def query_neo4j_graph(query: str, hops: int = 2) -> dict:
    """
    Full Neo4j GraphRAG query pipeline:
      1. Extract named entities from the user's question
      2. Fuzzy-match seed :Entity nodes in Cypher
      3. Traverse 1..hops relationships in Cypher
      4. Format subgraph context -> LLM answers
    """
    driver = get_driver()
    try:
        result = parse_json_response(
            call_llm(
                f"List the named entities in this question as a JSON array of strings only.\n"
                f"Question: {query}",
                max_tokens=100,
            )
        )
        query_entities = result if isinstance(result, list) else []
    except Exception:
        query_entities = [w.strip('",[]?') for w in query.split() if len(w) > 3]

    with driver.session() as session:
        # Step 2 — match seed nodes in Neo4j
        seed_nodes = []
        if query_entities:
            rows = session.run(
                """
                MATCH (n:Entity)
                WHERE ANY(term IN $terms WHERE toLower(n.id) CONTAINS toLower(term)
                                          OR toLower(term) CONTAINS toLower(n.id))
                RETURN DISTINCT n.id AS id
                """,
                terms=query_entities,
            )
            seed_nodes = [r["id"] for r in rows]

        if not seed_nodes:
            return {
                "method": "GraphRAG (Neo4j)",
                "answer": "No matching entities found in the Neo4j knowledge graph for this query.",
                "query_entities": query_entities,
                "seed_nodes": [],
                "subgraph": {"nodes": [], "edges": []},
                "steps": [],
            }

        # Step 3 — multi-hop traversal in Cypher (undirected pattern to follow both incoming & outgoing)
        hops_clamped = max(1, min(int(hops), 4))
        rel_rows = session.run(
            f"""
            MATCH (seed:Entity) WHERE seed.id IN $seeds
            MATCH path = (seed)-[r:REL*1..{hops_clamped}]-(neighbor:Entity)
            UNWIND relationships(path) AS rel
            WITH DISTINCT startNode(rel) AS a, rel, endNode(rel) AS b
            RETURN a.id AS source, b.id AS target, rel.relation AS relation
            """,
            seeds=seed_nodes,
        )
        unique_edges = [dict(r) for r in rel_rows]

        # Collect all visited nodes (seeds + any endpoint of a traversed edge)
        visited_ids = set(seed_nodes)
        for e in unique_edges:
            visited_ids.add(e["source"])
            visited_ids.add(e["target"])

        node_rows = session.run(
            """
            MATCH (n:Entity) WHERE n.id IN $ids
            RETURN n.id AS id, coalesce(n.type, '?') AS type, coalesce(n.description, '') AS description
            """,
            ids=list(visited_ids),
        )
        subgraph_nodes = [dict(r) for r in node_rows]

    # Step 4 — build subgraph context for the LLM
    node_lines = [
        f"  [{n['type']}] {n['id']}: {n['description']}"
        for n in subgraph_nodes
    ]
    edge_lines = [
        f"  {e['source']} --[{e['relation']}]--> {e['target']}"
        for e in unique_edges
    ]
    context = (
        "ENTITIES IN SUBGRAPH:\n" + "\n".join(node_lines) +
        "\n\nRELATIONSHIPS:\n" + "\n".join(edge_lines)
    )

    # Step 5 — LLM answers from the Neo4j subgraph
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

    steps = [
        {"label": "1. Extract entities from query",          "detail": str(query_entities)},
        {"label": "2. Find seed nodes in Neo4j",             "detail": str(seed_nodes)},
        {"label": f"3. Cypher traverse 1..{hops_clamped} hops", "detail": f"Reached {len(subgraph_nodes)} connected entities"},
        {"label": "4. Build subgraph context",               "detail": f"{len(unique_edges)} unique relationships collected"},
        {"label": "5. LLM answers from subgraph",            "detail": "LLM sees the Neo4j relationship graph, not raw documents"},
    ]

    return {
        "method": "GraphRAG (Neo4j)",
        "answer": answer,
        "query_entities": query_entities,
        "seed_nodes": seed_nodes,
        "subgraph": {"nodes": subgraph_nodes, "edges": unique_edges},
        "steps": steps,
        "how_it_retrieved": (
            f"Matched {len(seed_nodes)} seed nodes in Neo4j. "
            f"Cypher traversed {hops_clamped} hops → reached {len(subgraph_nodes)} entities."
        ),
    }
