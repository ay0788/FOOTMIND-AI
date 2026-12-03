"""Run python -m src.graph.build_graph [--dry-run] [--output evidence.json]."""

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from src.graph.connection import database, get_driver
from src.graph.validation import DATA_PATH, LABEL_KEYS, graph_records, prepare

LOG = logging.getLogger(__name__)


def import_graph(data, driver=None, batch_size: int = 250) -> dict:
    """Import atomically, with bounded UNWIND batches and no deletion.

    All data writes share one transaction. A failed import cannot expose a
    partially imported sample. Intended for the project's 1,000â€“2,000 shots.
    """
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer")
    nodes, edges = graph_records(data)
    driver = driver or get_driver()
    driver.verify_connectivity()
    with driver.session(database=database()) as session:
        for query in Path(__file__).with_name("schema.cypher").read_text().split(";"):
            if query.strip():
                session.run(query).consume()

        def write(tx):
            for label, rows in nodes.items():
                key = LABEL_KEYS[label]
                query = (
                    f"UNWIND $rows AS row MERGE (n:{label} "
                    f"{{namespace: $namespace, {key}: row.{key}}}) SET n += row"
                )
                for start in range(0, len(rows), batch_size):
                    tx.run(
                        query,
                        rows=rows[start : start + batch_size],
                        namespace=data.namespace,
                    ).consume()
            groups = {}
            for edge in edges:
                group = (edge["source_label"], edge["type"], edge["target_label"])
                groups.setdefault(group, []).append(edge)
            for (a, rel, b), rows in groups.items():
                query = (
                    f"UNWIND $rows AS row MATCH (a:{a} {{namespace: $namespace, "
                    f"{LABEL_KEYS[a]}: row.source}}), (b:{b} {{namespace: $namespace, "
                    f"{LABEL_KEYS[b]}: row.target}}) MERGE (a)-[:{rel}]->(b)"
                )
                for start in range(0, len(rows), batch_size):
                    tx.run(
                        query,
                        rows=rows[start : start + batch_size],
                        namespace=data.namespace,
                    ).consume()
            return {
                "namespace": data.namespace,
                "nodes": {k: len(v) for k, v in nodes.items()},
                "relationships": dict(Counter(e["type"] for e in edges)),
                "unresolved_assists": data.unresolved_assists,
                "status": "imported",
            }

        summary = session.execute_write(write)
    LOG.info("Imported %s shots into %s", len(data.frame), data.namespace)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DATA_PATH)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    data = prepare(args.csv)
    if args.dry_run:
        nodes, edges = graph_records(data)
        result = {
            "status": "validated_csv_only",
            "namespace": data.namespace,
            "nodes": {k: len(v) for k, v in nodes.items()},
            "relationships": dict(Counter(e["type"] for e in edges)),
            "unresolved_assists": data.unresolved_assists,
            "rows": len(data.frame),
            "columns": list(data.frame.columns),
            "missing_values": data.frame.eq("").sum().to_dict(),
        }
    else:
        result = import_graph(data)
    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
