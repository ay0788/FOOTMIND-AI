"""05 — Architecture & validation (conclusion de la soutenance)."""
import plotly.graph_objects as go
import streamlit as st

from core import ui
from core.data import REAL_SHOTS
from core.xg_model import FEATURES, MODEL_PATH

ctx = st.session_state["ctx"]
ui.hero("05 — ARCHITECTURE & VALIDATION", "Comment les quatre moteurs communiquent",
        "Une chaîne de traitement commune : chaque membre produit un artefact, le Studio les assemble",
        [("Python", ""), ("Scikit-learn", ""), ("Neo4j", ""), ("Streamlit", "on")], visual="graph")

steps = [
    ("SOURCE", "Understat", "shots.csv\nfixtures.csv\nplayers.csv", ui.MUTED),
    ("MEMBRE 1", "Data Intelligence", "Nettoyage · jointures\nfeatures · EDA\n→ football_shots.csv", ui.BLUE),
    ("MEMBRE 2", "Predictive xG Engine", "3 modèles ML\névaluation\n→ best_xg_model.pkl", ui.ORANGE),
    ("MEMBRE 3", "Knowledge Graph", "Nœuds · relations\nrequêtes Cypher\n→ graph_service.py", ui.EMERALD),
    ("MEMBRE 4", "Intelligence Studio", "Overview · Shot Explorer\nxG Lab\nKnowledge Explorer", ui.TEXT),
]
W, H = 1200, 230
xs = [110 + i * 245 for i in range(len(steps))]
parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="display:block;margin:.2rem 0 .6rem 0">',
         '<defs><filter id="pg"><feGaussianBlur stdDeviation="6" result="b"/><feMerge><feMergeNode in="b"/>'
         '<feMergeNode in="SourceGraphic"/></feMerge></filter></defs>']
for i in range(len(steps) - 1):
    x0, x1 = xs[i] + 85, xs[i + 1] - 85
    path = f"M{x0},115 C{x0 + 40},70 {x1 - 40},160 {x1},115"
    parts.append(f'<path id="p{i}" d="{path}" fill="none" stroke="#1E3A30" stroke-width="3"/>'
                 f'<path d="{path}" fill="none" stroke="#10B981" stroke-width="2" stroke-dasharray="5 9" '
                 f'style="animation:dash 1.1s linear infinite"/>')
    for k in range(3):
        parts.append(f'<circle r="4.5" fill="#8EF0C9" filter="url(#pg)"><animateMotion dur="2.4s" begin="{k * .8 + i * .3:.1f}s" '
                     f'repeatCount="indefinite"><mpath href="#p{i}"/></animateMotion></circle>')
for x, (k, t, sub, color) in zip(xs, steps):
    lines = sub.split("\n")
    parts.append(f'<rect x="{x - 85}" y="40" width="170" height="150" rx="18" fill="#0F1A22" stroke="{color}" '
                 f'stroke-opacity=".7" stroke-width="1.5"/><rect x="{x - 85}" y="40" width="170" height="4" rx="2" fill="{color}"/>'
                 f'<text x="{x}" y="72" text-anchor="middle" font-family="JetBrains Mono" font-size="11" letter-spacing="2.5" '
                 f'fill="{color}">{k}</text><text x="{x}" y="100" text-anchor="middle" font-family="Space Grotesk" '
                 f'font-weight="700" font-size="15" fill="#E6EDF3">{t}</text>')
    for j, ln in enumerate(lines):
        parts.append(f'<text x="{x}" y="{128 + j * 18}" text-anchor="middle" font-family="Inter" font-size="11.5" '
                     f'fill="#8B9BAB">{ln}</text>')
parts.append("</svg>")
st.markdown("".join(parts), unsafe_allow_html=True)

ui.section("A", "État des artefacts branchés", "ce que le Studio utilise en ce moment")
status = [
    ("football_shots.csv (Membre 1)", REAL_SHOTS.exists(), "data/football_shots.csv",
     "Échantillon synthétique de 1 500 tirs au schéma Understat"),
    ("best_xg_model.pkl (Membre 2)", ctx.models["external"] is not None, "artifacts/best_xg_model.pkl",
     "3 modèles de démonstration entraînés à la volée"),
    ("Neo4j via graph_service.py (Membre 3)", ctx.graph.name == "neo4j", "variables NEO4J_URI / USER / PASSWORD",
     "Graphe NetworkX en mémoire, même schéma et mêmes requêtes"),
]
for name, ok, where, fallback in status:
    st.markdown(f"{'🟢' if ok else '🟡'} **{name}** : "
                + (f"branché (`{where}`)" if ok else f"absent, remplacé par : {fallback}. Pour brancher : `{where}`."))

ui.section("B", "Évaluation des modèles xG", "jeu de test stratifié (25 %)")
m = ctx.models["metrics"]
c1, c2 = st.columns([1, 1])
with c1:
    st.dataframe(m.round(4), hide_index=True, width="stretch")
    st.caption(f"Features : {', '.join(FEATURES)}. Meilleur modèle (log loss) : **{ctx.models['best']}**.")
with c2:
    fig = go.Figure(go.Bar(x=m["ROC AUC"], y=m["Modèle"], orientation="h",
                           marker=dict(color=[ui.EMERALD if n == ctx.models["best"] else ui.NEUTRAL for n in m["Modèle"]],
                                       cornerradius=4),
                           text=[f"{v:.3f}" for v in m["ROC AUC"]], textposition="outside",
                           textfont=dict(color=ui.MUTED), hovertemplate="%{y}<br>AUC %{x:.3f}<extra></extra>"))
    fig.update_layout(height=230, xaxis_range=[0.5, 1], xaxis_title="ROC AUC (plus haut = mieux)",
                      yaxis_autorange="reversed")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

ui.section("C", "Limites assumées", "distinguer exigences et innovations")
st.markdown("""
- **Pas de données de tracking** : formations, pressing et déplacements sans ballon ne sont pas analysables avec Understat.
- **Le what-if est une estimation du modèle**, pas un effet causal : il fait varier la position toutes choses égales par ailleurs.
- **Petits échantillons** : l'écart buts − xG d'un joueur sur une saison partielle est très bruité.
- **Zones** : découpage géométrique simple, choisi pour être lisible et reproductible.
- **Graphe** : seules les relations réellement présentes dans les données sont importées ; la validation Cypher ↔ Pandas le vérifie.
""")
