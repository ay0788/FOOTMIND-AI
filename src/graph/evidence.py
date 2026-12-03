"""Generate report artifacts: python -m src.graph.evidence [--import-graph]."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from src.graph.build_graph import import_graph
from src.graph.graph_service import GraphService
from src.graph.validation import graph_records, pandas_results, prepare
from src.graph.visualization import network_html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import-graph", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2] / "reports/member3"
    for directory in ("figures", "screenshots", "query_results", "test_results"):
        (root / directory).mkdir(parents=True, exist_ok=True)

    def save(name, value):
        (root / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    data = prepare()
    nodes, edges = graph_records(data)
    references = pandas_results(data)
    save(
        "data_validation.json",
        {
            "source": "Shared CSV; not database evidence",
            "namespace": data.namespace,
            "rows": len(data.frame),
            "columns": list(data.frame.columns),
            "empty_values": data.frame.eq("").sum().to_dict(),
            "expected_nodes": {k: len(v) for k, v in nodes.items()},
            "expected_relationships": dict(Counter(e["type"] for e in edges)),
            "unresolved_assists": data.unresolved_assists,
        },
    )
    for query, rows in references.items():
        save(
            f"query_results/{query}_pandas.json",
            {"source": "Pandas reference, not Cypher execution", "rows": rows},
        )
    if args.import_graph:
        save("import.json", import_graph(data))
    service = GraphService(data.namespace)
    stats = service.get_graph_statistics()
    save("connection_and_counts.json", stats)
    if not stats["ok"] or stats["data"]["nodes"]["Shot"] != len(data.frame):
        print("CSV evidence saved; Neo4j unavailable or sample not imported.")
        return
    validation = {}
    for query, expected in references.items():
        result = service.query(query, 1000)
        save(f"query_results/{query}_neo4j.json", result)
        actual = result["data"]
        equal = (
            result["ok"]
            and len(actual) == len(expected)
            and all(
                all(
                    math.isclose(a[k], value, rel_tol=1e-10, abs_tol=1e-12)
                    if isinstance(value, float)
                    else a[k] == value
                    for k, value in e.items()
                )
                for a, e in zip(actual, expected)
            )
        )
        validation[query] = {"matches_pandas": equal, "rows": len(actual)}
    save("query_validation.json", validation)
    save(
        "schema.json",
        service._run(
            "SHOW CONSTRAINTS YIELD name, type, labelsOrTypes, properties RETURN name, type, labelsOrTypes, properties"
        ),
    )
    first = data.frame.iloc[0]
    for kind, key in [
        ("Player", first.player_id),
        ("Team", first.shooting_team),
        ("Shot", first.shot_id),
        ("Overview", None),
    ]:
        result = service.network(kind, key, 10)
        save(f"figures/{kind.lower()}_network.json", result)
        if result["ok"]:
            (root / f"figures/{kind.lower()}_network.html").write_text(
                network_html(result["data"]), encoding="utf-8"
            )
    print("Real Neo4j evidence saved:", validation)


if __name__ == "__main__":
    main()
