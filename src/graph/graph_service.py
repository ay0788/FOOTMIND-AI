"""Serializable graph APIs for M4. No Streamlit imports or offline substitution."""

from functools import lru_cache
from pathlib import Path

from neo4j.exceptions import DriverError, Neo4jError

from src.graph.connection import database, get_driver
from src.graph.validation import DATA_PATH, LABEL_KEYS, identifier, prepare

QUERIES = {
    part.strip().splitlines()[0][3:]: "\n".join(part.strip().splitlines()[1:])
    for part in Path(__file__).with_name("queries.cypher").read_text().split(";")
    if part.strip()
}
QUESTIONS = {
    "Q1": (
        "Quels joueurs tirent le plus ?",
        "Le volume mesure les tirs observés, pas leur qualité.",
    ),
    "Q2": (
        "Quels joueurs cumulent le plus de xG ?",
        "Le cumul combine volume et qualité des occasions.",
    ),
    "Q3": (
        "Qui contribue aux tirs assistés ?",
        "Seules les assistances résolues sont comptées ; il ne s’agit pas des passes décisives sur buts.",
    ),
    "Q4": (
        "Quelles équipes créent les tirs les plus dangereux en moyenne ?",
        "La moyenne décrit la qualité par tir ; comparer aussi les effectifs.",
    ),
    "Q5": (
        "Quelles zones produisent les meilleures occasions ?",
        "La moyenne est descriptive et ne démontre pas un effet causal de la zone.",
    ),
}


def limit_value(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
        raise ValueError("limit must be an integer from 1 to 1000")
    return limit


class GraphService:
    """Inject a driver and namespace for tests or a specific immutable sample.

    Every method returns {ok, data, error, namespace}. Invalid parameters raise
    ValueError; connectivity/authentication errors return a sanitized envelope.
    Successful queries with no matches return empty lists, never invented data.
    """

    def __init__(self, namespace: str, driver=None):
        if not isinstance(namespace, str) or not namespace.startswith("footmind:"):
            raise ValueError("Expected a footmind namespace")
        self.namespace, self.driver = namespace, driver

    def _result(self, data, error=None):
        return {
            "ok": error is None,
            "data": data,
            "error": error,
            "namespace": self.namespace,
        }

    def _run(self, query: str, **params) -> dict:
        try:
            driver = self.driver or get_driver()
            with driver.session(
                database=database(), default_access_mode="READ"
            ) as session:
                rows = session.execute_read(
                    lambda tx: tx.run(query, namespace=self.namespace, **params).data()
                )
            return self._result(rows)
        except (DriverError, Neo4jError, ValueError):
            return self._result(
                [],
                "Neo4j unavailable or graph query failed; check configuration and database logs.",
            )

    def query(self, query_id: str, limit: int = 10) -> dict:
        if query_id not in QUERIES:
            raise ValueError("Unknown query_id; use Q1–Q5")
        return self._run(QUERIES[query_id], limit=limit_value(limit))

    def get_top_shooters(self, limit: int = 10) -> dict:
        return self.query("Q1", limit)

    def get_top_xg_players(self, limit: int = 10) -> dict:
        return self.query("Q2", limit)

    def get_assist_contributors(self, limit: int = 10) -> dict:
        return self.query("Q3", limit)

    def get_team_xg_rankings(self) -> dict:
        return self.query("Q4", 1000)

    def get_dangerous_zones(self) -> dict:
        return self.query("Q5", 1000)

    def get_graph_statistics(self) -> dict:
        result = self._run("""
            CALL { MATCH (n {namespace: $namespace})
                   UNWIND labels(n) AS label RETURN collect({label: label}) AS nodes }
            CALL { MATCH (a {namespace: $namespace})-[r]->(b {namespace: $namespace})
                   RETURN collect(type(r)) AS relationships }
            RETURN nodes, relationships""")
        if not result["ok"]:
            return result
        from collections import Counter

        row = result["data"][0]
        counts = Counter(n["label"] for n in row["nodes"])
        relations = dict(Counter(row["relationships"]))
        result["data"] = {
            "nodes": {label: counts[label] for label in LABEL_KEYS},
            "relationships": relations,
            "total_relationships": sum(relations.values()),
        }
        return result

    def get_cognitive_insight(self, query_id: str) -> dict:
        result = self.query(query_id)
        question, interpretation = QUESTIONS[query_id]
        result["data"] = {
            "question": question,
            "query_id": query_id,
            "rows": result["data"],
            "interpretation": interpretation
            + " Résultats limités à l’échantillon partagé de tirs.",
            "has_results": bool(result["data"]),
        }
        return result

    def network(self, kind: str, entity_id: str | None = None, limit: int = 25) -> dict:
        """Return at most 50 shots and their immediate entities, with true directions."""
        limit_value(limit)
        if limit > 50:
            raise ValueError("Network limit must not exceed 50 shots")
        patterns = {
            "Player": "(c:Player {namespace: $namespace, player_id: $id})-[:TAKES_SHOT|ASSISTS]->(s:Shot)",
            "Team": "(s:Shot)-[:FOR_TEAM]->(c:Team {namespace: $namespace, team_id: $id})",
            "Match": "(s:Shot)-[:OCCURS_IN]->(c:Match {namespace: $namespace, fixture_id: $id})",
            "Shot": "(s:Shot {shot_id: $id})",
            "Overview": "(s:Shot)",
        }
        if kind not in patterns:
            raise ValueError("Unknown network kind")
        if kind in ("Player", "Match", "Shot"):
            entity_id = identifier(entity_id)
        elif kind == "Team" and (
            not isinstance(entity_id, str) or not entity_id.strip()
        ):
            raise ValueError("team_id must be an exact team name")
        result = self._run(
            f"""
            MATCH {patterns[kind]} WHERE s.namespace = $namespace
            WITH DISTINCT s ORDER BY s.shot_id LIMIT $selection_limit
            WITH collect(s) AS selected
            UNWIND selected AS s
            MATCH (s)-[r]-(n) WHERE n.namespace = $namespace
            WITH selected, collect(DISTINCT n) + selected AS candidates
            UNWIND candidates AS n
            WITH selected, collect(DISTINCT n) AS ns
            UNWIND ns AS a
            MATCH (a)-[r]->(b) WHERE b IN ns
            RETURN DISTINCT properties(a) AS source, labels(a)[0] AS source_label,
                properties(b) AS target, labels(b)[0] AS target_label, type(r) AS type
            """,
            id=entity_id,
            selection_limit=limit + 1,
        )
        if not result["ok"]:
            return result
        rows = result["data"]
        shot_ids = sorted(
            {
                p["shot_id"]
                for row in rows
                for p in [row["source"], row["target"]]
                if "shot_id" in p
            }
        )
        selected_ids = set(shot_ids[:limit])
        rows = [
            r
            for r in rows
            if all(
                p.get("shot_id") in selected_ids
                for p in [r["source"], r["target"]]
                if "shot_id" in p
            )
        ]
        # Remove context entities belonging only to the extra truncation probe shot.
        active = set()

        def uid(label, props):
            return label + ":" + props[LABEL_KEYS[label]]

        for row in rows:
            if "Shot" in (row["source_label"], row["target_label"]):
                active.update(
                    uid(row[k + "_label"], row[k]) for k in ("source", "target")
                )
        nodes, edges = {}, {}
        for row in rows:
            a, b = [uid(row[k + "_label"], row[k]) for k in ("source", "target")]
            if a not in active or b not in active:
                continue
            for key in ("source", "target"):
                label, props = row[key + "_label"], dict(row[key])
                props.pop("namespace", None)
                node_id = uid(label, props)
                nodes[node_id] = {
                    "id": node_id,
                    "label": props.get("name", props[LABEL_KEYS[label]]),
                    "type": label,
                    "properties": props,
                }
            eid = a + "|" + row["type"] + "|" + b
            edges[eid] = {"id": eid, "source": a, "target": b, "type": row["type"]}
        shots = [
            n["properties"]["understat_xg"]
            for n in nodes.values()
            if n["type"] == "Shot"
        ]
        result["data"] = {
            "nodes": sorted(nodes.values(), key=lambda n: n["id"]),
            "edges": sorted(edges.values(), key=lambda e: e["id"]),
            "truncated": len(shot_ids) > limit,
            "shot_limit": limit,
            "statistics": {
                "shots": len(shots),
                "total_xg": sum(shots),
                "mean_xg": sum(shots) / len(shots) if shots else None,
            },
            "scope": "Displayed shots only; sample, not full season",
        }
        return result

    def get_player_network(self, player_id: str, limit: int = 25) -> dict:
        return self.network("Player", player_id, limit)

    def get_team_network(self, team_id: str, limit: int = 25) -> dict:
        return self.network("Team", team_id, limit)

    def get_match_network(self, fixture_id: str, limit: int = 25) -> dict:
        return self.network("Match", fixture_id, limit)


@lru_cache(maxsize=4)
def _service_for_file(path: str, modified: int, size: int) -> GraphService:
    return GraphService(prepare(path).namespace)


def default_service() -> GraphService:
    stat = DATA_PATH.stat()
    return _service_for_file(str(DATA_PATH), stat.st_mtime_ns, stat.st_size)


def get_graph_statistics() -> dict:
    return default_service().get_graph_statistics()


def get_top_shooters(limit: int = 10) -> dict:
    return default_service().get_top_shooters(limit)


def get_top_xg_players(limit: int = 10) -> dict:
    return default_service().get_top_xg_players(limit)


def get_assist_contributors(limit: int = 10) -> dict:
    return default_service().get_assist_contributors(limit)


def get_team_xg_rankings() -> dict:
    return default_service().get_team_xg_rankings()


def get_dangerous_zones() -> dict:
    return default_service().get_dangerous_zones()


def get_player_network(player_id: str) -> dict:
    return default_service().get_player_network(player_id)


def get_team_network(team_id: str) -> dict:
    return default_service().get_team_network(team_id)


def get_match_network(fixture_id: str) -> dict:
    return default_service().get_match_network(fixture_id)


def get_cognitive_insight(query_id: str) -> dict:
    return default_service().get_cognitive_insight(query_id)
