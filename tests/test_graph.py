"""Graph unit tests: run without a database."""

import json
from unittest.mock import MagicMock

import pandas as pd
import pytest
from neo4j.exceptions import ServiceUnavailable

from src.graph.graph_service import QUERIES, GraphService
from src.graph.validation import (
    DATA_PATH,
    graph_records,
    identifier,
    pandas_results,
    prepare,
)
from src.graph.visualization import network_html, to_networkx


@pytest.fixture(scope="module")
def data():
    return prepare()


def test_actual_shared_sample(data):
    assert len(data.frame) == 1500
    assert data.frame.shot_id.is_unique
    assert data.frame.player_id.nunique() > 100
    nodes, edges = graph_records(data)
    assert len(nodes["Shot"]) == 1500
    assert len(
        {
            (e["source_label"], e["source"], e["type"], e["target_label"], e["target"])
            for e in edges
        }
    ) == len(edges)
    assert {e["type"] for e in edges} == {
        "PLAYS_FOR",
        "PARTICIPATES_IN",
        "TAKES_SHOT",
        "OCCURS_IN",
        "HAS_SITUATION",
        "LOCATED_IN",
        "ASSISTS",
        "FOR_TEAM",
    }
    assert (
        sum(e["type"] == "ASSISTS" for e in edges) == data.frame.assist_id.notna().sum()
    )
    for rel in ("TAKES_SHOT", "OCCURS_IN", "HAS_SITUATION", "LOCATED_IN", "FOR_TEAM"):
        assert sum(e["type"] == rel for e in edges) == 1500
    registry = {
        label: {str(row[next(iter(row))]) for row in rows}
        for label, rows in nodes.items()
    }
    for e in edges:
        assert e["source"] in registry[e["source_label"]]
        assert e["target"] in registry[e["target_label"]]


@pytest.mark.parametrize(
    "column,value",
    [
        ("shot_id", "bad"),
        ("side", "unknown"),
        ("understat_xg", "nan"),
        ("x", "1.1"),
        ("minute", "2.5"),
        ("zone", "invented"),
        ("shooting_team", "invented"),
        ("player_id", ""),
    ],
)
def test_reject_corrupt_data(tmp_path, column, value):
    frame = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False)
    frame.loc[0, column] = value
    path = tmp_path / "bad.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        prepare(path)


def test_duplicates_and_unresolved_assists(tmp_path):
    frame = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False)
    frame.loc[0, "assisted_by"] = "Not a known player"
    path = tmp_path / "sample.csv"
    frame.to_csv(path, index=False)
    adapted = prepare(path)
    assert adapted.frame.iloc[0].assist_id is None
    assert adapted.unresolved_assists[0]["shot_id"] == frame.iloc[0].shot_id
    frame.loc[1, "shot_id"] = frame.loc[0, "shot_id"]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        prepare(path)


def test_pandas_totals_preserve_reference_xg(data):
    results = pandas_results(data)
    assert set(results) == set(QUERIES) == {"Q1", "Q2", "Q3", "Q4", "Q5"}
    for query in ("Q2", "Q4", "Q5"):
        assert sum(r["shots"] for r in results[query]) == 1500
        assert sum(r["total_xg"] for r in results[query]) == pytest.approx(
            data.frame.understat_xg.sum()
        )
        for row in results[query]:
            assert row["mean_xg"] == pytest.approx(row["total_xg"] / row["shots"])


def test_offline_service_and_invalid_inputs():
    driver = MagicMock()
    driver.session.side_effect = ServiceUnavailable("secret should never leak")
    service = GraphService("footmind:test", driver)
    result = service.get_top_shooters()
    assert result["ok"] is False and result["data"] == []
    assert "secret" not in json.dumps(result)
    for limit in (0, -1, 1001, True, 1.5, "10"):
        with pytest.raises(ValueError):
            service.get_top_shooters(limit)
    with pytest.raises(ValueError):
        service.query("MATCH (n) DETACH DELETE n")
    with pytest.raises(ValueError):
        service.get_player_network("not-an-id")
    with pytest.raises(ValueError):
        service.get_team_network("")
    with pytest.raises(ValueError):
        service.network("Overview", limit=51)


def test_empty_results_and_parameterization():
    driver = MagicMock()
    session = driver.session.return_value.__enter__.return_value
    session.execute_read.return_value = []
    service = GraphService("footmind:test", driver)
    assert service.get_top_shooters()["data"] == []
    assert service.get_cognitive_insight("Q1")["data"]["has_results"] is False
    tx = MagicMock()
    tx.run.return_value.data.return_value = []
    callback = session.execute_read.call_args.args[0]
    callback(tx)
    assert tx.run.call_args.kwargs == {"namespace": "footmind:test", "limit": 10}
    assert service.network("Overview")["data"]["nodes"] == []


def test_visualization_escape_and_direction():
    graph = {
        "nodes": [
            {
                "id": "Player:1",
                "label": "<script>alert(1)</script>",
                "type": "Player",
                "properties": {"name": "<b>unsafe</b>"},
            },
            {"id": "Shot:1", "label": "1", "type": "Shot", "properties": {}},
        ],
        "edges": [
            {"id": "e1", "source": "Player:1", "target": "Shot:1", "type": "TAKES_SHOT"}
        ],
    }
    nxgraph = to_networkx(graph)
    assert nxgraph.has_edge("Player:1", "Shot:1")
    assert not nxgraph.has_edge("Shot:1", "Player:1")
    html = network_html(graph)
    assert "<script>alert(1)</script>" not in html
    assert "TAKES_SHOT" in html


def test_identifier_precision():
    assert identifier("000123.0") == "123"
    assert identifier("9999999999999999999") == "9999999999999999999"
    for value in (True, None, "nan", "-1", "1.2"):
        with pytest.raises(ValueError):
            identifier(value)
