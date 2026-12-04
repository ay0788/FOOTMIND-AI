"""Point d'accès unique aux artefacts partagés (données, modèles, graphe)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from core.data import load_data
from core.graph_service import get_graph
from core.xg_model import get_models


@dataclass
class Context:
    shots: pd.DataFrame
    fixtures: pd.DataFrame
    source: str
    models: dict
    graph: object


def get_context() -> Context:
    shots, fixtures, source = load_data()
    key = f"{source}-{len(shots)}-{shots.xG.sum():.4f}"
    return Context(shots, fixtures, source, get_models(shots, key), get_graph(shots, fixtures, key))
