"""Opt-in real database checks: FOOTMIND_NEO4J_TEST=1 python -m pytest -m neo4j."""

import os

import pytest

from src.graph.build_graph import import_graph
from src.graph.graph_service import GraphService
from src.graph.validation import graph_records, pandas_results, prepare

pytestmark = [
    pytest.mark.neo4j,
    pytest.mark.skipif(
        os.getenv("FOOTMIND_NEO4J_TEST") != "1",
        reason="Set FOOTMIND_NEO4J_TEST=1 for real Neo4j integration",
    ),
]


def test_real_import_idempotence_queries_and_networks():
    data = prepare()
    first = import_graph(data)
    service = GraphService(data.namespace)
    before = service.get_graph_statistics()
    assert before["ok"], before["error"]
    assert before["data"]["nodes"] == first["nodes"]
    assert before["data"]["relationships"] == first["relationships"]
    import_graph(data)
    assert service.get_graph_statistics() == before
    for query, expected in pandas_results(data).items():
        result = service.query(query, 1000)
        assert result["ok"], result["error"]
        assert len(result["data"]) == len(expected)
        for actual_row, expected_row in zip(result["data"], expected):
            assert actual_row.keys() == expected_row.keys()
            for key, value in expected_row.items():
                assert actual_row[key] == (
                    pytest.approx(value) if isinstance(value, float) else value
                )
    _nodes, edges = graph_records(data)
    expected_edges = {
        (
            e["source_label"] + ":" + e["source"],
            e["type"],
            e["target_label"] + ":" + e["target"],
        )
        for e in edges
    }
    # Exact relationship identities, not merely matching totals.
    raw_edges = service._run("""MATCH (a {namespace: $namespace})-[r]->(b {namespace: $namespace})
        RETURN labels(a)[0] AS a, coalesce(a.player_id,a.team_id,a.fixture_id,a.shot_id,a.name) AS ak,
               type(r) AS rel, labels(b)[0] AS b,
               coalesce(b.player_id,b.team_id,b.fixture_id,b.shot_id,b.name) AS bk""")
    assert raw_edges["ok"]
    assert {
        (r["a"] + ":" + r["ak"], r["rel"], r["b"] + ":" + r["bk"])
        for r in raw_edges["data"]
    } == expected_edges
    row = data.frame.iloc[0]
    for kind, key in [
        ("Player", row.player_id),
        ("Team", row.shooting_team),
        ("Match", row.fixture_id),
        ("Shot", row.shot_id),
        ("Overview", None),
    ]:
        network = service.network(kind, key, 5)
        assert network["ok"] and network["data"]["nodes"]
        assert network["data"]["statistics"]["shots"] <= 5
        for edge in network["data"]["edges"]:
            assert (edge["source"], edge["type"], edge["target"]) in expected_edges
    assert service.get_player_network("999999999")["data"]["nodes"] == []
    assert GraphService("footmind:nonexistent").query("Q1")["data"] == []


def test_real_streamlit_page():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app/pages/04_Knowledge_Explorer.py"
    ).run(timeout=30)
    assert not app.exception
    assert not app.error
    assert not app.warning
    assert len(app.dataframe) == 1
    app.selectbox[1].select("Team").run(timeout=30)
    assert not app.exception and not app.error
