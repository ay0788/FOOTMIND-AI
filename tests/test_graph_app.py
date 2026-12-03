"""Exercise the actual Knowledge Explorer script with Streamlit AppTest."""

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def test_explorer_database_unavailable():
    with patch(
        "src.graph.graph_service.GraphService.get_graph_statistics",
        return_value={
            "ok": False,
            "data": [],
            "error": "Neo4j unavailable",
            "namespace": "test",
        },
    ):
        app = AppTest.from_file(
            Path(__file__).resolve().parents[1] / "app/pages/04_Knowledge_Explorer.py"
        ).run(timeout=20)
    assert not app.exception
    assert app.warning[0].value == "Neo4j unavailable"


def test_explorer_with_service_contract():
    stats = {
        "ok": True,
        "data": {
            "nodes": {"Shot": 1500},
            "relationships": {},
            "total_relationships": 0,
        },
    }
    insight = {
        "ok": True,
        "data": {"rows": [{"player": "Test", "shots": 1}], "interpretation": "Fixture"},
    }
    network = {
        "ok": True,
        "data": {
            "nodes": [],
            "edges": [],
            "truncated": False,
            "statistics": {"shots": 0},
        },
    }
    with (
        patch(
            "src.graph.graph_service.GraphService.get_graph_statistics",
            return_value=stats,
        ),
        patch(
            "src.graph.graph_service.GraphService.get_cognitive_insight",
            return_value=insight,
        ),
        patch("src.graph.graph_service.GraphService.network", return_value=network),
    ):
        app = AppTest.from_file(
            Path(__file__).resolve().parents[1] / "app/pages/04_Knowledge_Explorer.py"
        ).run(timeout=20)
        assert not app.exception
        assert len(app.dataframe) == 1
        app.selectbox[1].select("Team").run()
        assert not app.exception
