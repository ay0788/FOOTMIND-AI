"""Cognitive Knowledge Graph — service d'accès (Membre 3).

Schéma (6 types de nœuds, 7 types de relations) ::

    (:Player)-[:PLAYS_FOR]->(:Team)
    (:Player)-[:TAKES_SHOT]->(:Shot)
    (:Player)-[:ASSISTS]->(:Shot)
    (:Shot)-[:OCCURS_IN]->(:Match)
    (:Shot)-[:LOCATED_IN]->(:Zone)
    (:Shot)-[:HAS_SITUATION]->(:Situation)
    (:Team)-[:PLAYED_IN {side}]->(:Match)

Deux back-ends, même interface :

* ``Neo4jBackend``  — utilisé si les variables NEO4J_URI / NEO4J_USER /
  NEO4J_PASSWORD sont définies et que le paquet ``neo4j`` est installé.
* ``MemoryBackend`` — graphe NetworkX construit à partir des mêmes données.
  Les requêtes y sont résolues par PARCOURS DE GRAPHE (et non par groupby),
  ce qui permet une vraie validation croisée avec l'équivalent Pandas.
"""
from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

NODE_TYPES = ["Player", "Team", "Match", "Shot", "Zone", "Situation"]
REL_TYPES = ["PLAYS_FOR", "TAKES_SHOT", "ASSISTS", "OCCURS_IN", "LOCATED_IN", "HAS_SITUATION", "PLAYED_IN"]

# Filtre d'équipe commun à toutes les requêtes cognitives
_TEAM = "($team IS NULL OR t.name = $team)"


# --------------------------------------------------------------------------- #
# Les 5 requêtes cognitives : Cypher + équivalent Pandas + explication
# --------------------------------------------------------------------------- #
@dataclass
class CognitiveQuery:
    key: str
    title: str
    question: str
    cypher: str
    pandas_code: str
    explanation: str
    measure: str          # colonne affichée dans le graphique
    label: str            # colonne d'étiquette
    pandas_fn: Callable[[pd.DataFrame, int], pd.DataFrame]


def _p_top_shooters(df, limit):
    out = (df.groupby(["player", "team"])
           .agg(shots=("shot_id", "count"), goals=("is_goal", "sum"))
           .reset_index().sort_values(["shots", "goals", "player"], ascending=[False, False, True]).head(limit))
    return out.reset_index(drop=True)


def _p_top_xg(df, limit):
    out = (df.groupby(["player", "team"])
           .agg(xG=("xG", "sum"), goals=("is_goal", "sum"), shots=("shot_id", "count"))
           .reset_index())
    out["goals_minus_xG"] = out["goals"] - out["xG"]
    return out.sort_values("xG", ascending=False).head(limit).round(2).reset_index(drop=True)


def _p_assists(df, limit):
    a = df.dropna(subset=["player_assisted"])
    out = (a.groupby(["player_assisted", "team"])
           .agg(key_passes=("shot_id", "count"), xA=("xG", "sum"), assisted_goals=("is_goal", "sum"))
           .reset_index().rename(columns={"player_assisted": "assister"}))
    return out.sort_values("xA", ascending=False).head(limit).round(2).reset_index(drop=True)


def _p_teams(df, limit):
    out = (df.groupby("team")
           .agg(shots=("shot_id", "count"), xG=("xG", "sum"), goals=("is_goal", "sum"),
                big_chances=("xG", lambda s: int((s >= 0.3).sum())))
           .reset_index())
    out["xG_per_shot"] = out["xG"] / out["shots"]
    return out.sort_values("xG_per_shot", ascending=False).head(limit).round(3).reset_index(drop=True)


def _p_zones(df, limit):
    out = (df.groupby("zone")
           .agg(shots=("shot_id", "count"), avg_xG=("xG", "mean"), goals=("is_goal", "sum"))
           .reset_index())
    out["conversion"] = out["goals"] / out["shots"]
    return out.sort_values("avg_xG", ascending=False).head(limit).round(3).reset_index(drop=True)


QUERIES: list[CognitiveQuery] = [
    CognitiveQuery(
        key="shooters", title="Meilleurs tireurs",
        question="Quels joueurs tentent le plus leur chance ?",
        cypher=f"""MATCH (p:Player)-[:PLAYS_FOR]->(t:Team)
WHERE {_TEAM}
MATCH (p)-[:TAKES_SHOT]->(s:Shot)
RETURN p.name AS player, t.name AS team,
       count(s) AS shots,
       sum(CASE WHEN s.result = 'Goal' THEN 1 ELSE 0 END) AS goals
ORDER BY shots DESC, goals DESC, player ASC
LIMIT $limit""",
        pandas_code="""(df.groupby(["player", "team"])
   .agg(shots=("shot_id", "count"), goals=("is_goal", "sum"))
   .sort_values(["shots", "goals"], ascending=False)
   .head(limit))""",
        explanation="Compte les relations **TAKES_SHOT** sortant de chaque joueur. "
                    "C'est une mesure de **volume** : elle indique qui est impliqué dans la finition, "
                    "pas la qualité des occasions. À lire avec la requête xG cumulé.",
        measure="shots", label="player", pandas_fn=_p_top_shooters),
    CognitiveQuery(
        key="xg", title="Meilleurs xG cumulés",
        question="Qui se crée les occasions les plus dangereuses ?",
        cypher=f"""MATCH (p:Player)-[:PLAYS_FOR]->(t:Team)
WHERE {_TEAM}
MATCH (p)-[:TAKES_SHOT]->(s:Shot)
WITH p, t, sum(s.xG) AS total_xG, count(s) AS shots,
     sum(CASE WHEN s.result = 'Goal' THEN 1 ELSE 0 END) AS goals
RETURN p.name AS player, t.name AS team,
       round(total_xG, 2) AS xG, goals, shots,
       round(goals - total_xG, 2) AS goals_minus_xG
ORDER BY total_xG DESC
LIMIT $limit""",
        pandas_code="""out = (df.groupby(["player", "team"])
         .agg(xG=("xG", "sum"), goals=("is_goal", "sum"),
              shots=("shot_id", "count")))
out["goals_minus_xG"] = out.goals - out.xG
out.sort_values("xG", ascending=False).head(limit)""",
        explanation="Somme la propriété **xG** de chaque nœud Shot relié au joueur. "
                    "Le xG cumulé mesure la **qualité totale** des occasions. "
                    "`goals_minus_xG` > 0 signale une sur-performance en finition "
                    "(souvent bruitée sur petit échantillon).",
        measure="xG", label="player", pandas_fn=_p_top_xg),
    CognitiveQuery(
        key="assists", title="Contributions par passes décisives",
        question="Quels joueurs créent les occasions de leurs coéquipiers ?",
        cypher=f"""MATCH (a:Player)-[:ASSISTS]->(s:Shot)
MATCH (a)-[:PLAYS_FOR]->(t:Team)
WHERE {_TEAM}
WITH a, t, count(s) AS key_passes, sum(s.xG) AS total_xA,
     sum(CASE WHEN s.result = 'Goal' THEN 1 ELSE 0 END) AS assisted_goals
RETURN a.name AS assister, t.name AS team, key_passes,
       round(total_xA, 2) AS xA, assisted_goals
ORDER BY total_xA DESC
LIMIT $limit""",
        pandas_code="""a = df.dropna(subset=["player_assisted"])
(a.groupby(["player_assisted", "team"])
  .agg(key_passes=("shot_id", "count"), xA=("xG", "sum"),
       assisted_goals=("is_goal", "sum"))
  .sort_values("xA", ascending=False).head(limit))""",
        explanation="Suit la relation **ASSISTS** (passe menant directement au tir). "
                    "Le **xA** est le xG des tirs que le joueur a servis : il récompense la "
                    "création d'occasions indépendamment de la finition du tireur.",
        measure="xA", label="assister", pandas_fn=_p_assists),
    CognitiveQuery(
        key="teams", title="Équipes les plus dangereuses",
        question="Quelle équipe crée les occasions de meilleure qualité ?",
        cypher=f"""MATCH (t:Team)<-[:PLAYS_FOR]-(:Player)-[:TAKES_SHOT]->(s:Shot)
WHERE {_TEAM}
WITH t, count(s) AS shots, sum(s.xG) AS xG,
     sum(CASE WHEN s.result = 'Goal' THEN 1 ELSE 0 END) AS goals,
     sum(CASE WHEN s.xG >= 0.3 THEN 1 ELSE 0 END) AS big_chances
RETURN t.name AS team, shots, round(xG, 3) AS xG, goals, big_chances,
       round(xG / shots, 3) AS xG_per_shot
ORDER BY xG_per_shot DESC
LIMIT $limit""",
        pandas_code="""out = (df.groupby("team")
         .agg(shots=("shot_id", "count"), xG=("xG", "sum"),
              goals=("is_goal", "sum"),
              big_chances=("xG", lambda s: (s >= 0.3).sum())))
out["xG_per_shot"] = out.xG / out.shots
out.sort_values("xG_per_shot", ascending=False)""",
        explanation="Agrège tous les tirs des joueurs d'une équipe. Le **xG par tir** répond "
                    "directement à la question du scénario : *pourquoi une équipe crée-t-elle des "
                    "occasions plus dangereuses ?* Une équipe peut tirer moins mais mieux. "
                    "Les *big chances* sont les tirs avec xG ≥ 0,30.",
        measure="xG_per_shot", label="team", pandas_fn=_p_teams),
    CognitiveQuery(
        key="zones", title="Zones de tir",
        question="Depuis quelles zones les tirs sont-ils les plus dangereux ?",
        cypher=f"""MATCH (t:Team)<-[:PLAYS_FOR]-(:Player)-[:TAKES_SHOT]->(s:Shot)
      -[:LOCATED_IN]->(z:Zone)
WHERE {_TEAM}
WITH z, count(s) AS shots, avg(s.xG) AS avg_xG,
     sum(CASE WHEN s.result = 'Goal' THEN 1 ELSE 0 END) AS goals
RETURN z.name AS zone, shots, round(avg_xG, 3) AS avg_xG, goals,
       round(toFloat(goals) / shots, 3) AS conversion
ORDER BY avg_xG DESC
LIMIT $limit""",
        pandas_code="""out = (df.groupby("zone")
         .agg(shots=("shot_id", "count"), avg_xG=("xG", "mean"),
              goals=("is_goal", "sum")))
out["conversion"] = out.goals / out.shots
out.sort_values("avg_xG", ascending=False)""",
        explanation="Parcourt le chemin Shot → **LOCATED_IN** → Zone. Les zones sont dérivées "
                    "des coordonnées (surface centrale, 6 mètres, entrée de surface…). "
                    "Le xG moyen par zone montre pourquoi la **distance et l'angle** dominent la "
                    "qualité d'une occasion.",
        measure="avg_xG", label="zone", pandas_fn=_p_zones),
]
QUERY_BY_KEY = {q.key: q for q in QUERIES}

PROFILE_CYPHER = """MATCH (p:Player {name: $name})-[:PLAYS_FOR]->(t:Team)
OPTIONAL MATCH (p)-[:TAKES_SHOT]->(s:Shot)
WITH p, t, count(s) AS shots, sum(s.xG) AS xG,
     sum(CASE WHEN s.result = 'Goal' THEN 1 ELSE 0 END) AS goals
OPTIONAL MATCH (p)-[:ASSISTS]->(a:Shot)
RETURN p.name AS player, t.name AS team, shots, round(xG, 2) AS xG, goals,
       count(a) AS key_passes, round(sum(a.xG), 2) AS xA"""

PARTNERS_CYPHER = """// Duos créateur -> finisseur autour du joueur
MATCH (a:Player)-[:ASSISTS]->(s:Shot)<-[:TAKES_SHOT]-(f:Player)
WHERE a.name = $name OR f.name = $name
RETURN a.name AS creator, f.name AS finisher,
       count(s) AS chances, round(sum(s.xG), 2) AS xG,
       sum(CASE WHEN s.result = 'Goal' THEN 1 ELSE 0 END) AS goals
ORDER BY xG DESC LIMIT 8"""


# --------------------------------------------------------------------------- #
# Back-end mémoire (NetworkX)
# --------------------------------------------------------------------------- #
def nid(label: str, key) -> str:
    return f"{label}:{key}"


class MemoryBackend:
    name = "memory"

    def __init__(self, shots: pd.DataFrame, fixtures: pd.DataFrame):
        g = nx.MultiDiGraph()
        for r in fixtures.itertuples():
            g.add_node(nid("Match", r.match_id), label="Match", name=f"{r.home_team} – {r.away_team}",
                       match_id=int(r.match_id), date=str(pd.Timestamp(r.date).date()))
            for side, team in (("home", r.home_team), ("away", r.away_team)):
                g.add_node(nid("Team", team), label="Team", name=team)
                g.add_edge(nid("Team", team), nid("Match", r.match_id), type="PLAYED_IN", side=side)
        for r in shots.itertuples():
            p, t, s = nid("Player", r.player), nid("Team", r.team), nid("Shot", r.shot_id)
            g.add_node(p, label="Player", name=r.player, position=getattr(r, "position", "NA"))
            g.add_node(t, label="Team", name=r.team)
            if not g.has_edge(p, t):
                g.add_edge(p, t, type="PLAYS_FOR")
            g.add_node(s, label="Shot", name=f"Shot #{r.shot_id}", shot_id=int(r.shot_id), xG=float(r.xG),
                       result=r.result, minute=int(r.minute), shotType=r.shotType,
                       distance=round(float(r.distance), 1))
            g.add_edge(p, s, type="TAKES_SHOT")
            if isinstance(r.player_assisted, str) and r.player_assisted:
                a = nid("Player", r.player_assisted)
                g.add_node(a, label="Player", name=r.player_assisted)
                if not any(d.get("type") == "PLAYS_FOR" for _, _, d in g.out_edges(a, data=True)):
                    g.add_edge(a, t, type="PLAYS_FOR")
                g.add_edge(a, s, type="ASSISTS")
            g.add_node(nid("Zone", r.zone), label="Zone", name=r.zone)
            g.add_node(nid("Situation", r.situation), label="Situation", name=r.situation)
            g.add_edge(s, nid("Match", r.match_id), type="OCCURS_IN")
            g.add_edge(s, nid("Zone", r.zone), type="LOCATED_IN")
            g.add_edge(s, nid("Situation", r.situation), type="HAS_SITUATION")
        self.g = g

    # ----- helpers de parcours ------------------------------------------------
    def _out(self, n, rel):
        return [v for _, v, d in self.g.out_edges(n, data=True) if d["type"] == rel]

    def _in(self, n, rel):
        return [u for u, _, d in self.g.in_edges(n, data=True) if d["type"] == rel]

    def _team_of(self, player_node):
        teams = self._out(player_node, "PLAYS_FOR")
        return self.g.nodes[teams[0]]["name"] if teams else None

    def nodes_of(self, label):
        return [n for n, d in self.g.nodes(data=True) if d["label"] == label]

    # ----- API publique ---------------------------------------------------------
    def stats(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        nodes = pd.Series([d["label"] for _, d in self.g.nodes(data=True)]).value_counts()
        rels = pd.Series([d["type"] for *_, d in self.g.edges(data=True)]).value_counts()
        return (nodes.rename_axis("label").reset_index(name="count"),
                rels.rename_axis("type").reset_index(name="count"))

    def run_query(self, key: str, team: str | None, limit: int) -> pd.DataFrame:
        """Résolution par parcours du graphe (indépendante de Pandas groupby)."""
        rows = []
        if key in ("shooters", "xg"):
            for p in self.nodes_of("Player"):
                tname = self._team_of(p)
                if team and tname != team:
                    continue
                shots = [self.g.nodes[s] for s in self._out(p, "TAKES_SHOT")]
                if not shots:
                    continue
                goals = sum(s["result"] == "Goal" for s in shots)
                xg = sum(s["xG"] for s in shots)
                rows.append({"player": self.g.nodes[p]["name"], "team": tname, "shots": len(shots),
                             "goals": goals, "xG": xg, "goals_minus_xG": goals - xg})
            df = pd.DataFrame(rows)
            if key == "shooters":
                return (df.sort_values(["shots", "goals", "player"], ascending=[False, False, True])[["player", "team", "shots", "goals"]]
                        .head(limit).reset_index(drop=True))
            return (df.sort_values("xG", ascending=False)[["player", "team", "xG", "goals", "shots",
                                                           "goals_minus_xG"]].head(limit).round(2).reset_index(drop=True))
        if key == "assists":
            for p in self.nodes_of("Player"):
                tname = self._team_of(p)
                if team and tname != team:
                    continue
                shots = [self.g.nodes[s] for s in self._out(p, "ASSISTS")]
                if not shots:
                    continue
                rows.append({"assister": self.g.nodes[p]["name"], "team": tname, "key_passes": len(shots),
                             "xA": sum(s["xG"] for s in shots),
                             "assisted_goals": sum(s["result"] == "Goal" for s in shots)})
            return pd.DataFrame(rows).sort_values("xA", ascending=False).head(limit).round(2).reset_index(drop=True)
        if key == "teams":
            for t in self.nodes_of("Team"):
                tname = self.g.nodes[t]["name"]
                if team and tname != team:
                    continue
                shots = [self.g.nodes[s] for p in self._in(t, "PLAYS_FOR") for s in self._out(p, "TAKES_SHOT")]
                if not shots:
                    continue
                xg = sum(s["xG"] for s in shots)
                rows.append({"team": tname, "shots": len(shots), "xG": round(xg, 3),
                             "goals": sum(s["result"] == "Goal" for s in shots),
                             "big_chances": sum(s["xG"] >= 0.3 for s in shots),
                             "xG_per_shot": round(xg / len(shots), 3)})
            return pd.DataFrame(rows).sort_values("xG_per_shot", ascending=False).head(limit).reset_index(drop=True)
        if key == "zones":
            acc = defaultdict(lambda: [0, 0.0, 0])
            for t in self.nodes_of("Team"):
                if team and self.g.nodes[t]["name"] != team:
                    continue
                for p in self._in(t, "PLAYS_FOR"):
                    for s in self._out(p, "TAKES_SHOT"):
                        z = self.g.nodes[self._out(s, "LOCATED_IN")[0]]["name"]
                        acc[z][0] += 1
                        acc[z][1] += self.g.nodes[s]["xG"]
                        acc[z][2] += self.g.nodes[s]["result"] == "Goal"
            for z, (n, xg, gl) in acc.items():
                rows.append({"zone": z, "shots": n, "avg_xG": round(xg / n, 3), "goals": gl,
                             "conversion": round(gl / n, 3)})
            return pd.DataFrame(rows).sort_values("avg_xG", ascending=False).head(limit).reset_index(drop=True)
        raise KeyError(key)

    def player_profile(self, name: str) -> tuple[dict, pd.DataFrame]:
        p = nid("Player", name)
        shots = [self.g.nodes[s] for s in self._out(p, "TAKES_SHOT")]
        assisted = [self.g.nodes[s] for s in self._out(p, "ASSISTS")]
        prof = {"player": name, "team": self._team_of(p), "shots": len(shots),
                "xG": round(sum(s["xG"] for s in shots), 2), "goals": sum(s["result"] == "Goal" for s in shots),
                "key_passes": len(assisted), "xA": round(sum(s["xG"] for s in assisted), 2)}
        duo = defaultdict(lambda: [0, 0.0, 0])
        for s in self._out(p, "TAKES_SHOT"):
            for a in self._in(s, "ASSISTS"):
                k = (self.g.nodes[a]["name"], name)
                duo[k][0] += 1; duo[k][1] += self.g.nodes[s]["xG"]; duo[k][2] += self.g.nodes[s]["result"] == "Goal"
        for s in self._out(p, "ASSISTS"):
            for f in self._in(s, "TAKES_SHOT"):
                k = (name, self.g.nodes[f]["name"])
                duo[k][0] += 1; duo[k][1] += self.g.nodes[s]["xG"]; duo[k][2] += self.g.nodes[s]["result"] == "Goal"
        partners = pd.DataFrame([{"creator": a, "finisher": f, "chances": n, "xG": round(x, 2), "goals": gl}
                                 for (a, f), (n, x, gl) in duo.items()])
        if not partners.empty:
            partners = partners.sort_values("xG", ascending=False).head(8).reset_index(drop=True)
        return prof, partners

    def ego(self, label: str, key, max_shots: int = 20) -> nx.MultiDiGraph:
        """Sous-graphe centré sur une entité (profondeur 2, tirs limités aux plus gros xG)."""
        center = nid(label, key)
        g = self.g
        keep = {center}
        first = set(g.successors(center)) | set(g.predecessors(center))
        shots1 = sorted([n for n in first if g.nodes[n]["label"] == "Shot"],
                        key=lambda n: -g.nodes[n]["xG"])[:max_shots]
        others1 = [n for n in first if g.nodes[n]["label"] != "Shot"]
        if label == "Team":
            others1 = [n for n in others1 if g.nodes[n]["label"] == "Player"] + \
                      [n for n in others1 if g.nodes[n]["label"] == "Match"][:6]
        keep |= set(shots1) | set(others1)
        for s in shots1:   # contexte de chaque tir : zone, situation, match, tireur/passeur
            keep |= set(g.successors(s)) | set(g.predecessors(s))
        if label == "Match":
            for s in shots1:
                keep |= set(g.predecessors(s))
        return g.subgraph(keep).copy()

    def shot_path(self, shot_id: int) -> list[tuple[str, str, str]]:
        """Chemin cognitif d'un tir : (label, nom, relation entrante)."""
        s = nid("Shot", shot_id)
        if s not in self.g:
            return []
        g = self.g
        shooter = self._in(s, "TAKES_SHOT")[0]
        path = [("Player", g.nodes[shooter]["name"], ""),
                ("Shot", f"#{shot_id} · xG {g.nodes[s]['xG']:.2f}", "TAKES_SHOT")]
        for rel in ("OCCURS_IN", "LOCATED_IN", "HAS_SITUATION"):
            tgt = self._out(s, rel)[0]
            path.append((g.nodes[tgt]["label"], g.nodes[tgt]["name"], rel))
        assist = self._in(s, "ASSISTS")
        if assist:
            path.append(("Player", g.nodes[assist[0]]["name"], "ASSISTS (entrant)"))
        return path


# --------------------------------------------------------------------------- #
# Back-end Neo4j (même interface)
# --------------------------------------------------------------------------- #
class Neo4jBackend:  # pragma: no cover - nécessite une base Neo4j
    name = "neo4j"

    def __init__(self, uri: str, user: str, password: str, fallback: MemoryBackend):
        from neo4j import GraphDatabase
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.driver.verify_connectivity()
        self.fallback = fallback   # utilisé pour le rendu ego / chemin si besoin

    def _run(self, cypher: str, **params) -> pd.DataFrame:
        with self.driver.session() as session:
            return pd.DataFrame([r.data() for r in session.run(cypher, **params)])

    def stats(self):
        nodes = self._run("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS count ORDER BY count DESC")
        rels = self._run("MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count ORDER BY count DESC")
        return nodes, rels

    def run_query(self, key: str, team: str | None, limit: int) -> pd.DataFrame:
        return self._run(QUERY_BY_KEY[key].cypher, team=team, limit=int(limit))

    def ego(self, label: str, key, max_shots: int = 20) -> nx.MultiDiGraph:
        prop = "shot_id" if label == "Shot" else "match_id" if label == "Match" else "name"
        rows = self._run(
            f"""MATCH (c:{label} {{{prop}: $key}})
            CALL {{ WITH c MATCH (c)-[r]-(n) RETURN r, n
                    ORDER BY coalesce(n.xG, 0) DESC LIMIT $cap }}
            OPTIONAL MATCH (n)-[r2]-(m) WHERE n:Shot AND NOT m:Shot
            RETURN c, r, n, collect(DISTINCT [r2, m]) AS ctx""",
            key=key, cap=max_shots + 30)
        g = nx.MultiDiGraph()

        def add(node):
            lab = list(node.labels)[0]
            k = node.get("shot_id") or node.get("match_id") or node.get("name")
            g.add_node(nid(lab, k), label=lab, name=node.get("name", f"{lab} {k}"), **dict(node))
            return nid(lab, k)

        for row in rows.itertuples() if not rows.empty else []:
            c, n = add(row.c), add(row.n)
            g.add_edge(c, n, type=row.r.type)
            for r2, m in row.ctx:
                if r2 is not None:
                    g.add_edge(n, add(m), type=r2.type)
        return g

    def shot_path(self, shot_id: int):
        return self.fallback.shot_path(shot_id)

    def player_profile(self, name: str):
        prof = self._run(PROFILE_CYPHER, name=name)
        partners = self._run(PARTNERS_CYPHER, name=name)
        return (prof.iloc[0].to_dict() if not prof.empty else {}), partners


# --------------------------------------------------------------------------- #
# Fabrique
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Construction du Knowledge Graph…")
def get_graph(_shots: pd.DataFrame, _fixtures: pd.DataFrame, data_key: str):
    memory = MemoryBackend(_shots, _fixtures)
    uri = os.getenv("NEO4J_URI")
    if uri:
        try:
            return Neo4jBackend(uri, os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", ""), memory)
        except Exception as exc:  # pragma: no cover
            st.warning(f"Connexion Neo4j impossible ({exc}). Graphe en mémoire utilisé.")
    return memory


def compare_results(graph_df: pd.DataFrame, pandas_df: pd.DataFrame, key_col: str) -> tuple[bool, str]:
    """Vérifie que Cypher/graphe et Pandas renvoient les mêmes lignes (tolérance 1e-2)."""
    if graph_df.empty and pandas_df.empty:
        return True, "Les deux résultats sont vides."
    a = graph_df.set_index(key_col)
    b = pandas_df.set_index(key_col)
    if set(a.index) != set(b.index):
        diff = set(a.index) ^ set(b.index)
        return False, f"Entités différentes : {sorted(map(str, diff))[:5]}"
    cols = [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(a[c])]
    gap = max((np.abs(a.loc[b.index, c].astype(float) - b[c].astype(float)).max() for c in cols), default=0)
    if gap > 1e-2:
        return False, f"Écart numérique maximal : {gap:.4f}"
    return True, f"{len(a)} lignes identiques sur {len(cols)} mesures (écart max {gap:.1e})."
