"""Strict adapter for the shared M1 sample; no resampling or invented identities."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.prepare_data import determiner_zone

DATA_PATH = Path(__file__).resolve().parents[2] / "data/processed/football_shots.csv"
LABEL_KEYS = {
    "Player": "player_id",
    "Team": "team_id",
    "Match": "fixture_id",
    "Shot": "shot_id",
    "Situation": "name",
    "Zone": "name",
}


@dataclass
class PreparedData:
    frame: pd.DataFrame
    namespace: str
    unresolved_assists: list[dict]


def identifier(value: object) -> str:
    """Normalize decimal integer identifiers without floating point conversion."""
    import re

    value = str(value).strip()
    if not re.fullmatch(r"[0-9]+(?:\.0+)?", value):
        raise ValueError("Identifier must be a nonnegative integer")
    return str(int(value.split(".")[0]))


def prepare(path: str | Path = DATA_PATH) -> PreparedData:
    raw = Path(path).read_bytes()
    df = pd.read_csv(BytesIO(raw), dtype=str, keep_default_na=False)
    required = {
        "shot_id",
        "player_id",
        "fixture_id",
        "player",
        "shooting_team",
        "home",
        "away",
        "side",
        "date",
        "score",
        "minute",
        "x",
        "y",
        "understat_xg",
        "distance",
        "angle",
        "zone",
        "situation",
        "assisted_by",
    }
    if required - set(df):
        raise ValueError(f"Missing columns: {sorted(required - set(df))}")
    for col in required - {"assisted_by"}:
        if df[col].str.strip().eq("").any():
            raise ValueError(f"Missing {col}")
    for col in ("shot_id", "player_id", "fixture_id"):
        df[col] = df[col].map(identifier)
    if df.shot_id.duplicated().any():
        raise ValueError("Duplicate shot_id")
    for col, low, high in [
        ("x", 0, 1),
        ("y", 0, 1),
        ("understat_xg", 0, 1),
        ("minute", 0, 130),
        ("distance", 0, 130),
        ("angle", 0, 180),
    ]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not (np.isfinite(df[col]) & df[col].between(low, high)).all():
            raise ValueError(f"Invalid {col}")
    if (df.minute % 1 != 0).any():
        raise ValueError("Noninteger minute")
    if not df.side.isin(["h", "a"]).all():
        raise ValueError("Invalid side")
    teams = df.home.where(df.side.eq("h"), df.away)
    if not teams.equals(df.shooting_team) or df.home.eq(df.away).any():
        raise ValueError("Inconsistent fixture team")
    if not df.apply(lambda r: determiner_zone(r.x, r.y), axis=1).equals(df.zone):
        raise ValueError("Zone differs from M1 definition")
    for key, cols in [
        ("player_id", ["player"]),
        ("fixture_id", ["home", "away", "date", "score"]),
    ]:
        if (df.groupby(key)[cols].nunique() > 1).any().any():
            raise ValueError(f"Inconsistent {key} association")
    registry = (
        df.groupby(["player", "shooting_team"])
        .player_id.agg(lambda s: sorted(set(s)))
        .to_dict()
    )
    assists, unresolved = [], []
    for r in df.itertuples():
        name = r.assisted_by.strip()
        candidates = registry.get((name, r.shooting_team), [])
        resolved = (
            candidates[0]
            if len(candidates) == 1 and candidates[0] != r.player_id
            else None
        )
        assists.append(resolved)
        if name and resolved is None:
            unresolved.append(
                {
                    "shot_id": r.shot_id,
                    "assisted_by": name,
                    "reason": "unobserved, ambiguous or self-assist",
                }
            )
    df["assist_id"] = pd.Series(assists, index=df.index, dtype=object)
    return PreparedData(df, "footmind:v1:" + sha256(raw).hexdigest(), unresolved)


def graph_records(data: PreparedData) -> tuple[dict, list[dict]]:
    """Build all nodes before edges, using only fixture and sample evidence."""
    nodes = {label: {} for label in LABEL_KEYS}
    edges = set()

    def node(label, key, **props):
        nodes[label][key] = {LABEL_KEYS[label]: key, **props}

    def edge(a, ak, rel, b, bk):
        edges.add((a, ak, rel, b, bk))

    for r in data.frame.itertuples():
        node("Player", r.player_id, name=r.player)
        node("Match", r.fixture_id, date=r.date, score=r.score)
        for team in (r.home, r.away):
            node("Team", team, name=team)
            edge("Team", team, "PARTICIPATES_IN", "Match", r.fixture_id)
        node(
            "Shot",
            r.shot_id,
            minute=int(r.minute),
            xG=float(r.understat_xg),
            understat_xg=float(r.understat_xg),
            x=float(r.x),
            y=float(r.y),
            distance=float(r.distance),
            angle=float(r.angle),
        )
        node("Situation", r.situation)
        node("Zone", r.zone)
        edge("Player", r.player_id, "PLAYS_FOR", "Team", r.shooting_team)
        edge("Player", r.player_id, "TAKES_SHOT", "Shot", r.shot_id)
        for rel, label, key in [
            ("OCCURS_IN", "Match", r.fixture_id),
            ("FOR_TEAM", "Team", r.shooting_team),
            ("HAS_SITUATION", "Situation", r.situation),
            ("LOCATED_IN", "Zone", r.zone),
        ]:
            edge("Shot", r.shot_id, rel, label, key)
        if r.assist_id:
            edge("Player", r.assist_id, "ASSISTS", "Shot", r.shot_id)
    return {label: list(values.values()) for label, values in nodes.items()}, [
        {"source_label": a, "source": ak, "type": rel, "target_label": b, "target": bk}
        for a, ak, rel, b, bk in sorted(edges)
    ]


def pandas_results(data: PreparedData) -> dict[str, list[dict]]:
    """Independent Pandas reference aggregations for all five Cypher queries."""
    df = data.frame

    def aggregate(frame, keys, name, sort):
        result = frame.groupby(keys, as_index=False).agg(
            shots=("shot_id", "size"),
            total_xg=("understat_xg", "sum"),
            mean_xg=("understat_xg", "mean"),
        )
        result = result.sort_values(
            [sort, name, keys[0]], ascending=[False, True, True]
        )
        return result

    p = aggregate(df, ["player_id", "player"], "player", "shots")
    x = aggregate(df, ["player_id", "player"], "player", "total_xg")
    a = (
        df[df.assist_id.notna()]
        .groupby("assist_id", as_index=False)
        .agg(assisted_shots=("shot_id", "size"), assisted_xg=("understat_xg", "sum"))
    )
    names = df.drop_duplicates("player_id").set_index("player_id").player
    a["player"] = a.assist_id.map(names)
    a = a.sort_values(
        ["assisted_shots", "player", "assist_id"], ascending=[False, True, True]
    )
    t = aggregate(
        df.rename(columns={"shooting_team": "team"}), ["team"], "team", "mean_xg"
    )
    z = aggregate(df, ["zone"], "zone", "mean_xg")
    return {
        "Q1": p[["player", "shots"]].to_dict("records"),
        "Q2": x[["player", "shots", "total_xg", "mean_xg"]].to_dict("records"),
        "Q3": a[["player", "assisted_shots", "assisted_xg"]].to_dict("records"),
        "Q4": t[["team", "shots", "total_xg", "mean_xg"]].to_dict("records"),
        "Q5": z[["zone", "shots", "mean_xg", "total_xg"]].to_dict("records"),
    }
