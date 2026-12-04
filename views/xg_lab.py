"""03 — xG Prediction Lab & What-if Shot Simulator."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import ui
from core.data import LAST_ACTIONS, SITUATIONS
from core.xg_model import build_features, predict_xg, xg_surface

ctx = st.session_state["ctx"]
shots, bundle = ctx.shots, ctx.models
ss = st.session_state

# ------------------------------------------------- tir d'origine ---------- #
origin_id = ss.get("lab_from_shot") or ss.get("selected_shot")
if origin_id is None:
    pool = ui.apply_filters(shots)
    pool = pool if len(pool) else shots
    far = pool[(pool.distance > 18) & (pool.situation == "OpenPlay")]   # démo : tir lointain en jeu
    origin_id = int((far if len(far) else pool).sort_values("xG").iloc[len(far if len(far) else pool) // 2].shot_id)
origin = shots[shots.shot_id == origin_id].iloc[0]

if ss.get("lab_loaded") != origin_id or "sim_dx" not in ss:           # (re)charger les caractéristiques du tir
    ss.lab_loaded = origin_id
    ss.sim_dx = float(np.clip(round((1 - origin.X) * 105 * 2) / 2, 0.5, 35.0))
    ss.sim_dy = float(np.clip(round((origin.Y - 0.5) * 68 * 2) / 2, -30.0, 30.0))
    ss.sim_situation = origin.situation
    ss.sim_body = origin.shotType
    ss.sim_action = origin.lastAction if origin.lastAction in LAST_ACTIONS else "None"
    ss.lab_last_click = None

# clic sur le terrain -> nouvelle position (traité avant la création des sliders)
click = ss.get("lab_pitch", {}) or {}
pts = click.get("selection", {}).get("points", []) if isinstance(click, dict) else []
if pts:
    p = pts[0]
    key = (round(p["x"], 1), round(p["y"], 1))
    if key != ss.get("lab_last_click") and p.get("y", 0) >= 70:
        ss.lab_last_click = key
        ss.sim_dx = float(np.clip(round((105 - p["y"]) * 2) / 2, 0.5, 35.0))
        ss.sim_dy = float(np.clip(round((p["x"] - 34) * 2) / 2, -30.0, 30.0))

ui.hero("03 — xG PREDICTION LAB", "What-if Shot Simulator",
        f"Tir de départ : #{origin.shot_id} · {origin.player} vs {origin.opponent} ({origin.minute}') · "
        "déplacez le tir, le modèle recalcule sa probabilité de but",
        [("predict_xg()", "on"),
         ("best_xg_model.pkl chargé" if bundle["external"] is not None else "Modèles de démonstration (entraînés sur l'échantillon)",
          "on" if bundle["external"] is not None else "warn")])

# ----------------------------------------------------- contrôles --------- #
model_names = (["best_xg_model.pkl"] if bundle["external"] is not None else []) + list(bundle["models"])
c = st.columns([1.3, 1, 1, 1])
model_name = c[0].selectbox("Modèle", model_names,
                            index=model_names.index(bundle["best"]) if bundle["external"] is None else 0,
                            help="Le meilleur modèle (log loss la plus faible) est présélectionné.")
situation = c[1].selectbox("Situation", SITUATIONS, key="sim_situation")
body = c[2].selectbox("Surface de contact", ["RightFoot", "LeftFoot", "Head"], key="sim_body")
action = c[3].selectbox("Dernière action", LAST_ACTIONS, key="sim_action")

s1, s2, s3 = st.columns([1, 1, 0.5])
s1.slider("Distance à la ligne de but (m)", 0.5, 35.0, step=0.5, key="sim_dx", format="%.1f m")
s2.slider("Décalage par rapport à l'axe  ← gauche · droite →", -30.0, 30.0, step=0.5, key="sim_dy", format="%+.1f m")
s3.write("")
if s3.button("↺ Position d'origine", width="stretch"):
    ss.lab_loaded = None
    st.rerun()

dx, dy = ss.sim_dx, ss.sim_dy
sim_X, sim_Y = 1 - dx / 105, 0.5 + dy / 68
orig_feat = build_features(origin.X, origin.Y, situation, body, action)
sim_feat = build_features(sim_X, sim_Y, situation, body, action)
xg_orig = float(predict_xg(orig_feat, bundle, model_name)[0])
xg_sim = float(predict_xg(sim_feat, bundle, model_name)[0])

left, right = st.columns([1.3, 1])
with left:
    xs, ys, z = xg_surface(bundle, model_name if model_name in bundle["models"] else None, situation, body, action)
    fig = ui.pitch_figure(height=600)
    fig.add_trace(go.Contour(x=xs, y=ys, z=z, colorscale=ui.XG_SCALE, opacity=0.75, zmin=0, zmax=max(0.6, z.max()),
                             contours=dict(showlines=True, coloring="heatmap", start=0.05, end=0.6, size=0.05,
                                           showlabels=True, labelfont=dict(size=10, color=ui.TEXT)),
                             line=dict(width=0.6, color="rgba(230,237,243,.35)"), showscale=True,
                             colorbar=dict(title="xG", thickness=10, len=0.55, y=0.7),
                             hovertemplate="xG modèle %{z:.3f}<extra>Paysage xG</extra>", name="Paysage xG",
                             showlegend=False))
    # grille cliquable invisible (1 m)
    gx, gy = np.meshgrid(np.arange(1, 68, 1.0), np.arange(70, 105, 1.0))
    fig.add_trace(go.Scatter(x=gx.ravel(), y=gy.ravel(), mode="markers", showlegend=False, hoverinfo="none",
                             marker=dict(size=9, color="rgba(0,0,0,0)"), name="grid"))
    ox, oy = origin.Y * 68, origin.X * 105
    sx, sy = sim_Y * 68, sim_X * 105
    fig.add_annotation(x=sx, y=sy, ax=ox, ay=oy, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                       arrowhead=3, arrowsize=1.2, arrowwidth=2, arrowcolor=ui.TEXT, opacity=0.8, text="")
    ui.add_angle_cone(fig, ox, oy, color=ui.MUTED, name="Angle d'origine")
    ui.add_angle_cone(fig, sx, sy)
    fig.add_trace(go.Scatter(x=[ox], y=[oy], mode="markers+text", name=f"Origine · xG {xg_orig:.3f}",
                             text=["origine"], textposition="bottom center", textfont=dict(color=ui.MUTED),
                             marker=dict(size=16, color=ui.SURFACE, line=dict(color=ui.TEXT, width=2.5))))
    fig.add_trace(go.Scatter(x=[sx], y=[sy], mode="markers+text", name=f"Simulation · xG {xg_sim:.3f}",
                             text=[f"{xg_sim:.2f}"], textposition="top center",
                             textfont=dict(color=ui.TEXT, size=14),
                             marker=dict(size=22, symbol="star", color=ui.EMERALD, line=dict(color=ui.BG, width=2))))
    fig.update_layout(clickmode="event+select",
                      legend=dict(orientation="h", y=0.02, x=0.02, font=dict(size=11), bgcolor="rgba(10,15,20,.7)"))
    st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key="lab_pitch",
                    config={"displayModeBar": False})
    st.caption("Cliquez n'importe où dans la moitié offensive pour y déplacer le tir. "
               "Les courbes de niveau montrent le xG prédit par le modèle sélectionné pour ce type de tir.")

with right:
    delta = xg_sim - xg_orig
    C = 2 * np.pi * 74
    ring = lambda v: C * (1 - min(max(v, 0), 1))
    color_d = ui.EMERALD if delta >= 0 else ui.ORANGE
    arrow = "=" if abs(delta) < 5e-4 else ("▲" if delta > 0 else "▼")
    st.markdown(f"""
<div class="fca-card" style="display:flex;gap:1.2rem;align-items:center">
  <svg viewBox="0 0 180 180" width="170" height="170" style="flex:none">
    <style>@keyframes ringIn {{ from {{ stroke-dashoffset:{C:.1f}; }} }}</style>
    <defs><linearGradient id="rg1" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#8EF0C9"/>
      <stop offset="1" stop-color="#0E8F68"/></linearGradient>
      <filter id="gl"><feGaussianBlur stdDeviation="3.5" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>
    <circle cx="90" cy="90" r="74" fill="none" stroke="#14232F" stroke-width="13"/>
    <circle cx="90" cy="90" r="74" fill="none" stroke="url(#rg1)" stroke-width="13" stroke-linecap="round" filter="url(#gl)"
      stroke-dasharray="{C:.1f}" stroke-dashoffset="{ring(xg_sim):.1f}" transform="rotate(-90 90 90)"
      style="animation:ringIn 1.1s cubic-bezier(.2,.8,.2,1) both"/>
    <circle cx="90" cy="90" r="56" fill="none" stroke="#14232F" stroke-width="5"/>
    <circle cx="90" cy="90" r="56" fill="none" stroke="#8B9BAB" stroke-width="5" stroke-linecap="round"
      stroke-dasharray="{2 * np.pi * 56:.1f}" stroke-dashoffset="{2 * np.pi * 56 * (1 - min(xg_orig, 1)):.1f}" transform="rotate(-90 90 90)"/>
    <text x="90" y="92" text-anchor="middle" font-family="Space Grotesk" font-weight="700" font-size="34" fill="#E6EDF3">{xg_sim:.3f}</text>
    <text x="90" y="114" text-anchor="middle" font-family="JetBrains Mono" font-size="10" fill="#8B9BAB" letter-spacing="2">xG SIMULÉ</text>
  </svg>
  <div>
    <div class="fca-kpi" style="border:none;padding:0;background:none;animation:none"><div class="lbl">{ui.esc(model_name)}</div></div>
    <div style="font-family:Space Grotesk;font-size:2rem;font-weight:700;color:{color_d}">{arrow} {abs(delta):.3f}</div>
    <div style="color:{ui.MUTED};font-size:.88rem">≈ <b style="color:{ui.TEXT}">{xg_sim:.0%}</b> de chances de marquer<br>
      <b style="color:{ui.TEXT}">{(xg_sim / xg_orig if xg_orig > 0 else 0):.1f}×</b> la position d'origine ({xg_orig:.3f})</div>
    <div style="margin-top:.5rem;font-size:.75rem;color:{ui.MUTED}">anneau vert : simulation · anneau gris : origine</div>
  </div>
</div>""", unsafe_allow_html=True)
    d_sim, a_sim = sim_feat.distance[0], sim_feat.angle[0]
    ui.facts([("Distance au but", f"{d_sim:.1f} m ({d_sim - orig_feat.distance[0]:+.1f})"),
              ("Angle visible", f"{a_sim:.0f}° ({a_sim - orig_feat.angle[0]:+.0f}°)"),
              ("xG source du tir réel", f"{origin.xG:.3f}")])
    # comparaison des 3 modèles sur le tir simulé
    rows = [{"Modèle": n, "Origine": float(predict_xg(orig_feat, bundle, n)[0]),
             "Simulation": float(predict_xg(sim_feat, bundle, n)[0])} for n in bundle["models"]]
    comp = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=comp["Modèle"], x=comp["Origine"], name="Origine", orientation="h",
                         marker=dict(color=ui.NEUTRAL, cornerradius=4),
                         hovertemplate="%{y}<br>%{x:.3f}<extra>Origine</extra>"))
    fig.add_trace(go.Bar(y=comp["Modèle"], x=comp["Simulation"], name="Simulation", orientation="h",
                         marker=dict(color=ui.EMERALD, cornerradius=4),
                         text=[f"{v:.3f}" for v in comp["Simulation"]], textposition="outside",
                         textfont=dict(color=ui.MUTED, size=11),
                         hovertemplate="%{y}<br>%{x:.3f}<extra>Simulation</extra>"))
    fig.update_layout(height=230, barmode="group", title=dict(text="Les 3 modèles sur le même tir", font=dict(size=13)),
                      xaxis_range=[0, max(comp[["Origine", "Simulation"]].max()) * 1.3], yaxis_autorange="reversed")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    # sensibilité à la distance (même décalage latéral)
    dist_grid = np.arange(1, 35.5, 0.5)
    feats = pd.concat([build_features(1 - d / 105, sim_Y, situation, body, action) for d in dist_grid])
    curve = predict_xg(feats, bundle, model_name)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dist_grid, y=curve, mode="lines", line=dict(color=ui.EMERALD, width=2.5),
                             fill="tozeroy", fillcolor="rgba(16,185,129,.08)", name="xG",
                             hovertemplate="%{x:.1f} m de la ligne<br>xG %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[dx], y=[xg_sim], mode="markers", marker=dict(size=12, color=ui.EMERALD,
                             symbol="star", line=dict(color=ui.BG, width=1.5)), hoverinfo="skip"))
    fig.update_layout(height=220, showlegend=False, xaxis_title="Distance à la ligne de but (m)",
                      yaxis_title="xG", title=dict(text=f"Sensibilité : reculer le tir (décalage {dy:+.1f} m)",
                                                   font=dict(size=13)))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

st.info("**Lecture responsable.** La variation affichée est une *estimation du modèle* quand on change la "
        "position du tir, toutes choses égales par ailleurs. Ce n'est pas une preuve causale : en match, se "
        "rapprocher du but modifie aussi la pression défensive, la position du gardien, etc., que les données "
        "Understat ne contiennent pas.", icon="ℹ️")

b1, b2, _ = st.columns([1, 1, 2])
if b1.button("← Retour au Shot Explorer", width="stretch"):
    st.switch_page("views/shot_explorer.py")
if b2.button("Explorer le tireur dans le graphe →", type="primary", width="stretch"):
    ss.kg_focus = ("Player", origin.player)
    st.switch_page("views/knowledge.py")

with st.expander("Évaluation des modèles (jeu de test, 25 %)"):
    st.dataframe(bundle["metrics"].round(4), hide_index=True, width="stretch")
    st.caption("ROC AUC : capacité à classer buts / non-buts (plus haut = mieux). Brier et log loss : "
               "qualité des probabilités (plus bas = mieux). La référence xG source sert de borne de comparaison.")
