
"""Couche données partagée par toutes les pages.

Ordre de priorité :
1. ``data/football_shots.csv`` produit par le Membre 1 (Understat nettoyé).
2. Sinon, un échantillon SYNTHÉTIQUE reproductible (1 500 tirs) qui imite le
   schéma Understat. Il sert uniquement à faire tourner le prototype et doit
   être remplacé par les vraies données avant la soutenance.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
REAL_SHOTS = ROOT / "data" / "football_shots.csv"

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
GOAL_WIDTH = 7.32

SITUATIONS = ["OpenPlay", "FromCorner", "SetPiece", "DirectFreekick", "Penalty"]
SHOT_TYPES = ["RightFoot", "LeftFoot", "Head"]
LAST_ACTIONS = ["Pass", "Cross", "Dribble", "Rebound", "Throughball", "None"]

# Regroupement des résultats Understat en 3 catégories lisibles
RESULT_GROUP = {
    "Goal": "But",
    "SavedShot": "Arrêté",
    "MissedShots": "Non cadré / contré",
    "BlockedShot": "Non cadré / contré",
    "ShotOnPost": "Non cadré / contré",
    "OwnGoal": "But",
}

# Effectifs d'exemple (noms utilisés comme libellés ; statistiques synthétiques)
SAMPLE_SQUADS: dict[str, list[tuple[str, str]]] = {
    "Liverpool": [("Mohamed Salah", "FW"), ("Luis Díaz", "FW"), ("Cody Gakpo", "FW"),
                  ("Darwin Núñez", "FW"), ("Diogo Jota", "FW"), ("Dominik Szoboszlai", "MF"),
                  ("Alexis Mac Allister", "MF"), ("Ryan Gravenberch", "MF"),
                  ("Trent Alexander-Arnold", "DF"), ("Virgil van Dijk", "DF")],
    "Arsenal": [("Bukayo Saka", "FW"), ("Kai Havertz", "FW"), ("Gabriel Martinelli", "FW"),
                ("Leandro Trossard", "FW"), ("Martin Ødegaard", "MF"), ("Declan Rice", "MF"),
                ("Thomas Partey", "MF"), ("Mikel Merino", "MF"), ("Gabriel Magalhães", "DF"),
                ("William Saliba", "DF")],
    "Chelsea": [("Cole Palmer", "FW"), ("Nicolas Jackson", "FW"), ("Noni Madueke", "FW"),
                ("Christopher Nkunku", "FW"), ("Pedro Neto", "FW"), ("Enzo Fernández", "MF"),
                ("Moisés Caicedo", "MF"), ("Jadon Sancho", "MF"), ("Marc Cucurella", "DF"),
                ("Levi Colwill", "DF")],
    "Manchester City": [("Erling Haaland", "FW"), ("Phil Foden", "FW"), ("Jérémy Doku", "FW"),
                        ("Savinho", "FW"), ("Kevin De Bruyne", "MF"), ("Bernardo Silva", "MF"),
                        ("İlkay Gündoğan", "MF"), ("Mateo Kovačić", "MF"), ("Josko Gvardiol", "DF"),
                        ("Rúben Dias", "DF")],
    "Newcastle United": [("Alexander Isak", "FW"), ("Anthony Gordon", "FW"), ("Harvey Barnes", "FW"),
                         ("Jacob Murphy", "FW"), ("Bruno Guimarães", "MF"), ("Sandro Tonali", "MF"),
                         ("Joelinton", "MF"), ("Joe Willock", "MF"), ("Fabian Schär", "DF"),
                         ("Dan Burn", "DF")],
    "Aston Villa": [("Ollie Watkins", "FW"), ("Jhon Durán", "FW"), ("Leon Bailey", "FW"),
                    ("Morgan Rogers", "FW"), ("Youri Tielemans", "MF"), ("John McGinn", "MF"),
                    ("Amadou Onana", "MF"), ("Jacob Ramsey", "MF"), ("Ezri Konsa", "DF"),
                    ("Pau Torres", "DF")],
}
TEAM_STRENGTH = {"Liverpool": 1.25, "Arsenal": 1.15, "Chelsea": 1.05, "Manchester City": 1.15,
                 "Newcastle United": 0.95, "Aston Villa": 0.9}
ROLE_WEIGHT = {"FW": 3.2, "MF": 1.4, "DF": 0.45}
STAR_BOOST = {"Mohamed Salah": 2.0, "Erling Haaland": 2.0, "Cole Palmer": 1.8, "Bukayo Saka": 1.6,
              "Alexander Isak": 1.7, "Ollie Watkins": 1.5, "Kai Havertz": 1.2}


# --------------------------------------------------------------------------- #
# Feature engineering (identique pour données réelles et synthétiques)
# --------------------------------------------------------------------------- #
def shot_geometry(x: np.ndarray | float, y: np.ndarray | float):
    """Distance (m) et angle de tir visible (degrés) à partir des coordonnées
    Understat normalisées (X=1 : ligne de but adverse, Y=0.5 : axe central)."""
    dx = (1.0 - np.asarray(x, dtype=float)) * PITCH_LENGTH
    dy = (np.asarray(y, dtype=float) - 0.5) * PITCH_WIDTH
    distance = np.sqrt(dx ** 2 + dy ** 2)
    half = GOAL_WIDTH / 2
    a1 = np.arctan2(dy + half, dx)
    a2 = np.arctan2(dy - half, dx)
    angle = np.degrees(np.abs(a1 - a2))
    return distance, angle


def shot_zone(x, y) -> np.ndarray:
    """Zone tactique lisible pour chaque tir (utilisée aussi comme nœud :Zone)."""
    dx = (1.0 - np.asarray(x, dtype=float)) * PITCH_LENGTH
    dy = (np.asarray(y, dtype=float) - 0.5) * PITCH_WIDTH
    zones = np.full(dx.shape, "Long range", dtype=object)
    in_box = (dx <= 16.5) & (np.abs(dy) <= 20.16)
    six = (dx <= 5.5) & (np.abs(dy) <= 9.16)
    zones[(dx <= 25) & ~in_box] = "Edge of box"
    zones[in_box & (np.abs(dy) > 9.16)] = "Wide box"
    zones[in_box & (np.abs(dy) <= 9.16)] = "Central box"
    zones[six] = "Six-yard box"
    zones[(dx > 16.5) & (np.abs(dy) > 20.16) & (dx <= 30)] = "Wide channel"
    return zones


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "distance" not in df.columns or "angle" not in df.columns:
        df["distance"], df["angle"] = shot_geometry(df["X"], df["Y"])
    if "zone" not in df.columns:
        df["zone"] = shot_zone(df["X"], df["Y"])
    df["is_header"] = (df["shotType"] == "Head").astype(int)
    df["is_goal"] = (df["result"] == "Goal").astype(int)
    df["result_group"] = df["result"].map(RESULT_GROUP).fillna("Non cadré / contré")
    df["pitch_x"] = df["Y"] * PITCH_WIDTH            # largeur (vue verticale)
    df["pitch_y"] = df["X"] * PITCH_LENGTH           # longueur, but en haut
    return df


# --------------------------------------------------------------------------- #
# Échantillon synthétique
# --------------------------------------------------------------------------- #
def _illustrative_xg(distance, angle, is_header, situation):
    """Formule utilisée UNIQUEMENT pour générer des données d'exemple crédibles."""
    z = -1.45 - 0.11 * distance + 0.028 * angle - 0.85 * is_header
    z = z + np.where(situation == "DirectFreekick", -0.6, 0.0)
    z = z + np.where(situation == "FromCorner", -0.25, 0.0)
    p = 1 / (1 + np.exp(-z))
    return np.where(situation == "Penalty", 0.76, p)


def generate_sample(n_shots: int = 1500, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    teams = list(SAMPLE_SQUADS)

    fixtures = []
    mid = 1000
    base_date = pd.Timestamp("2024-08-17")
    rnd = 0
    for leg in range(2):
        for i, home in enumerate(teams):
            for j, away in enumerate(teams):
                if i == j or (leg == 0 and j < i) or (leg == 1 and j > i):
                    continue
                fixtures.append({"match_id": mid, "home_team": home, "away_team": away,
                                 "date": base_date + pd.Timedelta(days=7 * rnd + int(rng.integers(0, 3)))})
                mid += 1
                rnd += 1
    fixtures = pd.DataFrame(fixtures).sort_values("date").reset_index(drop=True)
    fixtures["matchday"] = np.arange(1, len(fixtures) + 1)

    roster = [(t, p, r) for t, squad in SAMPLE_SQUADS.items() for p, r in squad]
    roster_df = pd.DataFrame(roster, columns=["team", "player", "position"])
    roster_df["player_id"] = np.arange(5001, 5001 + len(roster_df))
    roster_df["w"] = [ROLE_WEIGHT[r] * STAR_BOOST.get(p, 1.0) for _, p, r in roster]

    rows = []
    slots = []
    for _, fx in fixtures.iterrows():
        for side, team, opp in (("h", fx.home_team, fx.away_team), ("a", fx.away_team, fx.home_team)):
            slots.append((fx.match_id, fx.date, side, team, opp, TEAM_STRENGTH[team] / TEAM_STRENGTH[opp] ** 0.5))
    weights = np.array([s[5] for s in slots])
    counts = rng.multinomial(n_shots, weights / weights.sum())

    sid = 1
    for (match_id, date, side, team, opp, strength), k in zip(slots, counts):
        squad = roster_df[roster_df.team == team]
        p = squad.w.to_numpy() / squad.w.sum()
        for _ in range(k):
            pl = squad.iloc[rng.choice(len(squad), p=p)]
            situation = rng.choice(SITUATIONS, p=[0.72, 0.13, 0.08, 0.04, 0.03])
            if situation == "Penalty":
                X, Y = 1 - 11 / PITCH_LENGTH, 0.5
            elif situation == "DirectFreekick":
                X = rng.uniform(0.70, 0.80); Y = rng.uniform(0.3, 0.7)
            else:
                close = rng.random() < (0.55 + 0.12 * (strength - 1) + (0.15 if pl.position == "FW" else -0.1))
                dist = rng.gamma(4.0, 2.4) + 2 if close else rng.normal(23, 5)
                dist = float(np.clip(dist, 2.5, 38))
                spread = rng.normal(0, 0.5 if close else 0.42)
                X = 1 - (dist * np.cos(spread)) / PITCH_LENGTH
                Y = 0.5 + (dist * np.sin(spread)) / PITCH_WIDTH
                X = float(np.clip(X, 0.62, 0.995)); Y = float(np.clip(Y, 0.08, 0.92))
            shot_type = ("Head" if situation in ("FromCorner", "SetPiece") and rng.random() < 0.55
                         else rng.choice(["RightFoot", "LeftFoot", "Head"], p=[0.58, 0.32, 0.10]))
            if situation in ("Penalty", "DirectFreekick"):
                shot_type = rng.choice(["RightFoot", "LeftFoot"])
            last_action = ("Cross" if shot_type == "Head" else
                           "None" if situation in ("Penalty", "DirectFreekick") else
                           rng.choice(LAST_ACTIONS[:5], p=[0.48, 0.14, 0.18, 0.08, 0.12]))
            assister = None
            if last_action in ("Pass", "Cross", "Throughball"):
                mates = squad[squad.player != pl.player]
                mw = mates.position.map({"FW": 1.2, "MF": 2.0, "DF": 1.0}).to_numpy()
                mw = mw * np.where(mates.player.isin(["Kevin De Bruyne", "Trent Alexander-Arnold",
                                                       "Martin Ødegaard", "Bruno Guimarães", "Cole Palmer",
                                                       "Mohamed Salah", "Bukayo Saka"]), 2.2, 1.0)
                assister = mates.iloc[rng.choice(len(mates), p=mw / mw.sum())].player
            rows.append({"shot_id": sid, "match_id": match_id, "date": date, "h_a": side,
                         "team": team, "opponent": opp, "player": pl.player, "player_id": int(pl.player_id),
                         "position": pl.position, "minute": int(rng.integers(1, 95)),
                         "X": X, "Y": Y, "situation": situation, "shotType": shot_type,
                         "lastAction": last_action, "player_assisted": assister})
            sid += 1

    shots = pd.DataFrame(rows)
    dist, ang = shot_geometry(shots.X, shots.Y)
    xg = _illustrative_xg(dist, ang, (shots.shotType == "Head").to_numpy(), shots.situation.to_numpy())
    xg = np.clip(xg * np.exp(rng.normal(0, 0.18, len(xg))), 0.005, 0.97)
    shots["xG"] = np.round(xg, 4)
    goal = rng.random(len(shots)) < xg
    other = rng.choice(["SavedShot", "MissedShots", "BlockedShot", "ShotOnPost"], len(shots),
                       p=[0.36, 0.38, 0.23, 0.03])
    shots["result"] = np.where(goal, "Goal", other)
    shots = shots.sort_values(["date", "match_id", "minute"]).reset_index(drop=True)
    return shots, fixtures


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Chargement des données…")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Retourne (shots, fixtures, source) où source ∈ {"real", "sample"}."""
    if REAL_SHOTS.exists():
        shots = pd.read_csv(REAL_SHOTS)

        # Mapping automatique depuis les colonnes du CSV de M1 vers le schéma de l'app
        rename_map = {
            "x": "X",
            "y": "Y",
            "understat_xg": "xG",
            "shot_type": "shotType",
            "fixture_id": "match_id",
            "shooting_team": "team",
            "assisted_by": "player_assisted",
            "last_action": "lastAction",
            "home": "home_team",
            "away": "away_team",
            "h_team": "home_team",
            "a_team": "away_team",
            "side": "h_a",
        }
        shots = shots.rename(columns={k: v for k, v in rename_map.items() if k in shots.columns and v not in shots.columns})

        required = {"X", "Y", "xG", "result", "player", "situation", "shotType", "match_id"}
        missing = required - set(shots.columns)
        if missing:
            raise ValueError(f"football_shots.csv : colonnes manquantes {sorted(missing)}")

        if "h_a" in shots.columns:
            shots["h_a"] = shots["h_a"].astype(str).str.lower().str[0]  # 'home'/'h' -> 'h', 'away'/'a' -> 'a'

        if "team" not in shots.columns and {"h_a", "home_team", "away_team"}.issubset(shots.columns):
            shots["team"] = np.where(shots["h_a"] == "h", shots["home_team"], shots["away_team"])

        if "opponent" not in shots.columns and {"team", "home_team", "away_team"}.issubset(shots.columns):
            shots["opponent"] = np.where(shots["team"] == shots["home_team"], shots["away_team"], shots["home_team"])
        elif "opponent" not in shots.columns:
            shots["opponent"] = "Unknown"

        if "shot_id" not in shots.columns:
            shots["shot_id"] = shots.get("id", pd.Series(range(1, len(shots) + 1)))

        shots["date"] = pd.to_datetime(shots["date"])
        if "player_assisted" not in shots.columns:
            shots["player_assisted"] = None
        if "lastAction" not in shots.columns:
            shots["lastAction"] = "None"
        else:
            shots["lastAction"] = shots["lastAction"].fillna("None")
        if "position" not in shots.columns:
            shots["position"] = "NA"
        else:
            shots["position"] = shots["position"].fillna("NA")

        if {"home_team", "away_team"}.issubset(shots.columns):
            fx = (shots.groupby("match_id")
                  .agg(date=("date", "min"),
                       home_team=("home_team", "first"),
                       away_team=("away_team", "first"))
                  .reset_index().sort_values("date"))
        else:
            fx = (shots.groupby("match_id")
                  .agg(date=("date", "min"),
                       home_team=("team", lambda s: s[shots.loc[s.index, "h_a"] == "h"].iloc[0]
                                  if "h_a" in shots.columns and (shots.loc[s.index, "h_a"] == "h").any() else s.iloc[0]),
                       away_team=("opponent", lambda s: s[shots.loc[s.index, "h_a"] == "h"].iloc[0]
                                  if "h_a" in shots.columns and (shots.loc[s.index, "h_a"] == "h").any() else s.iloc[0]))
                  .reset_index().sort_values("date"))

        fx["matchday"] = np.arange(1, len(fx) + 1)
        return add_features(shots), fx, "real"

    shots, fixtures = generate_sample()
    return add_features(shots), fixtures, "sample"


def match_label(fixtures: pd.DataFrame) -> dict[int, str]:
    return {r.match_id: f"{r.home_team} – {r.away_team} · {pd.Timestamp(r.date):%d %b %Y}"
            for r in fixtures.itertuples()}