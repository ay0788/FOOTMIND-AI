"""M3 integration example inside M4's existing page; runnable independently."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import streamlit as st
import streamlit.components.v1 as components

from src.graph.graph_service import QUESTIONS, GraphService
from src.graph.validation import prepare
from src.graph.visualization import network_html

st.set_page_config(page_title="FootMind — Knowledge Explorer", layout="wide")
st.title("Knowledge Explorer")
st.caption(
    "Échantillon partagé EPL 2024/2025 · xG historique Understat · aucune prédiction ML"
)

try:
    data = prepare()
except (ValueError, OSError) as exc:
    st.error(f"Données indisponibles ou invalides : {exc}")
    st.stop()
service = GraphService(data.namespace)
stats = service.get_graph_statistics()
if not stats["ok"]:
    st.warning(stats["error"])
    st.info(
        "Configurer Neo4j puis exécuter python -m src.graph.build_graph depuis la racine."
    )
    st.stop()
if stats["data"]["nodes"]["Shot"] != len(data.frame):
    st.warning(
        "Le graphe de ce CSV est absent ou incomplet. Exécuter l’import avant exploration."
    )
    st.stop()
st.json(stats["data"])
query = st.selectbox(
    "Question cognitive", list(QUESTIONS), format_func=lambda q: QUESTIONS[q][0]
)
insight = service.get_cognitive_insight(query)
if insight["ok"]:
    st.dataframe(insight["data"]["rows"], use_container_width=True)
    st.caption(insight["data"]["interpretation"])
else:
    st.error(insight["error"])
kind = st.selectbox("Explorer", ["Player", "Team", "Match", "Shot", "Overview"])
frame = data.frame
choices = {
    "Player": dict(frame[["player_id", "player"]].drop_duplicates().values),
    "Team": {t: t for t in sorted(set(frame.home) | set(frame.away))},
    "Match": {
        r.fixture_id: f"{r.date} · {r.home} – {r.away}" for r in frame.itertuples()
    },
    "Shot": {r.shot_id: f"{r.shot_id} · {r.player}" for r in frame.itertuples()},
}
entity = None
if kind != "Overview":
    entity = st.selectbox("Entité", list(choices[kind]), format_func=choices[kind].get)
limit = st.slider("Nombre maximal de tirs affichés", 1, 50, 15)
network = service.network(kind, entity, limit)
if network["ok"]:
    if network["data"]["truncated"]:
        st.caption("Vue limitée : des tirs supplémentaires ne sont pas affichés.")
    st.json(network["data"]["statistics"])
    components.html(network_html(network["data"]), height=640, scrolling=True)
else:
    st.error(network["error"])
