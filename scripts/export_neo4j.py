"""Exporte la table des tirs vers Neo4j (Membre 3).

Usage :
    python scripts/export_neo4j.py              # écrit neo4j_import/*.csv + import.cypher
    NEO4J_URI=bolt://localhost:7687 NEO4J_PASSWORD=... python scripts/export_neo4j.py --push

Le schéma est exactement celui de core/graph_service.py, ce qui garantit que les
5 requêtes cognitives et la validation Cypher ↔ Pandas fonctionnent à l'identique.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from core.data import load_data  # noqa: E402

OUT = ROOT / "neo4j_import"

CYPHER = """// Contraintes (idempotent)
CREATE CONSTRAINT player_name IF NOT EXISTS FOR (n:Player) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT team_name IF NOT EXISTS FOR (n:Team) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT match_id IF NOT EXISTS FOR (n:Match) REQUIRE n.match_id IS UNIQUE;
CREATE CONSTRAINT shot_id IF NOT EXISTS FOR (n:Shot) REQUIRE n.shot_id IS UNIQUE;
CREATE CONSTRAINT zone_name IF NOT EXISTS FOR (n:Zone) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT situation_name IF NOT EXISTS FOR (n:Situation) REQUIRE n.name IS UNIQUE;

// Matchs et équipes
LOAD CSV WITH HEADERS FROM 'file:///matches.csv' AS r
MERGE (m:Match {match_id: toInteger(r.match_id)})
  SET m.name = r.home_team + ' – ' + r.away_team, m.date = date(r.date)
MERGE (h:Team {name: r.home_team}) MERGE (a:Team {name: r.away_team})
MERGE (h)-[:PLAYED_IN {side: 'home'}]->(m)
MERGE (a)-[:PLAYED_IN {side: 'away'}]->(m);

// Tirs + joueurs + contexte
LOAD CSV WITH HEADERS FROM 'file:///shots.csv' AS r
MERGE (p:Player {name: r.player})
MERGE (t:Team {name: r.team})
MERGE (p)-[:PLAYS_FOR]->(t)
MERGE (s:Shot {shot_id: toInteger(r.shot_id)})
  SET s.xG = toFloat(r.xG), s.result = r.result, s.minute = toInteger(r.minute),
      s.shotType = r.shotType, s.distance = toFloat(r.distance), s.angle = toFloat(r.angle),
      s.X = toFloat(r.X), s.Y = toFloat(r.Y)
MERGE (p)-[:TAKES_SHOT]->(s)
WITH r, s
MATCH (m:Match {match_id: toInteger(r.match_id)})
MERGE (s)-[:OCCURS_IN]->(m)
MERGE (z:Zone {name: r.zone}) MERGE (s)-[:LOCATED_IN]->(z)
MERGE (si:Situation {name: r.situation}) MERGE (s)-[:HAS_SITUATION]->(si);

// Passes décisives (passeur = coéquipier du tireur)
LOAD CSV WITH HEADERS FROM 'file:///shots.csv' AS r
WITH r WHERE r.player_assisted IS NOT NULL AND r.player_assisted <> ''
MATCH (s:Shot {shot_id: toInteger(r.shot_id)})
MERGE (a:Player {name: r.player_assisted})
MERGE (t:Team {name: r.team})
MERGE (a)-[:PLAYS_FOR]->(t)
MERGE (a)-[:ASSISTS]->(s);
"""


def main(push: bool = False):
    shots, fixtures, source = load_data()   # données réelles si data/football_shots.csv existe
    print(f"Source : {'football_shots.csv' if source == 'real' else 'échantillon synthétique'}")
    OUT.mkdir(exist_ok=True)
    cols = ["shot_id", "match_id", "player", "team", "player_assisted", "minute", "X", "Y", "xG", "result",
            "situation", "shotType", "distance", "angle", "zone"]
    shots[cols].to_csv(OUT / "shots.csv", index=False)
    fixtures.assign(date=pd.to_datetime(fixtures.date).dt.date)[["match_id", "home_team", "away_team", "date"]] \
        .to_csv(OUT / "matches.csv", index=False)
    (OUT / "import.cypher").write_text(CYPHER, encoding="utf-8")
    print(f"Écrit dans {OUT} : shots.csv, matches.csv, import.cypher "
          "(copier les CSV dans le dossier import/ de Neo4j).")
    if push:
        from neo4j import GraphDatabase
        drv = GraphDatabase.driver(os.environ["NEO4J_URI"],
                                   auth=(os.getenv("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"]))
        with drv.session() as s:
            for stmt in [c.strip() for c in CYPHER.split(";") if c.strip() and not c.strip().startswith("//")]:
                s.run(stmt)
        print("Import Neo4j terminé.")


if __name__ == "__main__":
    main("--push" in sys.argv)
