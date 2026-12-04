"""02 — Tactical Shot Explorer."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import ui

ctx = st.session_state["ctx"]
shots = ctx.shots
base = ui.apply_filters(shots)
ss = st.session_state

ui.hero("02 — TACTICAL SHOT EXPLORER", "Où naissent les occasions ?",
        f"{ui.scope_label()} · cliquez un tir sur le terrain pour l'analyser, le simuler et l'explorer dans le graphe",
        [("Filtres globaux actifs", "on"), ("Sélection partagée avec xG Lab et Knowledge Explorer", "")])

# --------------------------------------------------------- filtres locaux -- #
f1, f2, f3, f4 = st.columns([1, 1.2, 1.2, 1.1])
body = f1.multiselect("Surface de contact", ["RightFoot", "LeftFoot", "Head"], default=["RightFoot", "LeftFoot", "Head"])
results = f2.multiselect("Issue", list(ui.RESULT_COLORS), default=list(ui.RESULT_COLORS))
xg_rng = f3.slider("Plage de xG", 0.0, 1.0, (0.0, 1.0), 0.01)
mode = f4.radio("Vue", ["Tirs", "Densité", "Qualité (xG moyen)"], horizontal=True)

df = base[base.shotType.isin(body) & base.result_group.isin(results) & base.xG.between(*xg_rng)]
if df.empty:
    st.info("Aucun tir avec ces critères.")
    st.stop()

left, right = st.columns([1.25, 1])
with left:
    fig = ui.pitch_figure(height=620)
    if mode == "Tirs":
        if ss.selected_shot is not None and (shots.shot_id == ss.selected_shot).any():
            sr = shots[shots.shot_id == ss.selected_shot].iloc[0]
            ui.add_angle_cone(fig, sr.pitch_x, sr.pitch_y)
        ui.add_shots(fig, df, highlight=ss.selected_shot)
    else:
        z = "count" if mode == "Densité" else "avg"
        fig.add_trace(go.Histogram2d(
            x=df.pitch_x, y=df.pitch_y, z=df.xG if z == "avg" else None,
            histfunc="avg" if z == "avg" else "count",
            xbins=dict(start=0, end=68, size=68 / 10), ybins=dict(start=70, end=105, size=35 / 7),
            colorscale=ui.XG_SCALE, opacity=0.85, zsmooth=False,
            colorbar=dict(title="xG moy." if z == "avg" else "Tirs", thickness=10, len=0.6),
            hovertemplate=("xG moyen %{z:.3f}" if z == "avg" else "%{z} tirs") + "<extra></extra>"))
        fig.update_layout(showlegend=False)
    fig.update_layout(legend=dict(orientation="h", y=0.02, x=0.02, font=dict(size=11)))
    event = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points",
                            key="shot_map", config={"displayModeBar": False})
    pts = (event or {}).get("selection", {}).get("points", []) if mode == "Tirs" else []
    if pts and pts[0].get("customdata") is not None:
        picked = int(pts[0]["customdata"][0])
        if picked != ss.selected_shot:
            ss.selected_shot = picked
            st.rerun()
    st.caption(f"{len(df)} tirs affichés · taille du point proportionnelle au xG · ★ = but")

with right:
    options = df.sort_values("xG", ascending=False)
    labels = {r.shot_id: f"#{r.shot_id} · {r.player} {r.minute}' · xG {r.xG:.2f} · {r.result}"
              for r in options.itertuples()}
    ids = list(labels)
    if ss.selected_shot not in labels:          # démo : le but marqué de plus loin
        goals_ = options[options.is_goal == 1]
        ss.selected_shot = int(goals_.loc[goals_.distance.idxmax(), "shot_id"]) if len(goals_) else ids[0]
    choice = st.selectbox("Tir sélectionné (ou cliquez sur le terrain)", ids,
                          index=ids.index(ss.selected_shot), format_func=labels.get)
    if choice != ss.selected_shot:
        ss.selected_shot = choice
        st.rerun()
    r = shots[shots.shot_id == ss.selected_shot].iloc[0]
    pct = (shots.xG < r.xG).mean()
    st.markdown(
        f'<div class="fca-card"><div style="display:flex;justify-content:space-between;align-items:flex-end">'
        f'<div><div class="fca-kpi" style="border:none;padding:0;background:none"><div class="lbl">TIR #{r.shot_id}</div></div>'
        f'<h4 style="font-size:1.35rem;margin:.1rem 0">{ui.esc(r.player)}</h4>'
        f'<span style="color:{ui.MUTED}">{ui.esc(r.team)} vs {ui.esc(r.opponent)} · {r.minute}\' · {r.date:%d %b %Y}</span></div>'
        f'<div style="text-align:right"><div class="fca-gauge">{r.xG:.2f}</div>'
        f'<span style="color:{ui.MUTED};font-size:.8rem">xG · meilleur que {pct:.0%} des tirs</span></div></div></div>',
        unsafe_allow_html=True)
    ui.facts([("Distance", f"{r.distance:.1f} m"), ("Angle visible", f"{r.angle:.0f}°"),
              ("Issue", r.result_group), ("Situation", r.situation), ("Surface", r.shotType), ("Zone", r.zone)])
    if isinstance(r.player_assisted, str):
        st.caption(f"Passe décisive potentielle : **{r.player_assisted}** ({r.lastAction})")

    # chemin cognitif
    st.markdown("**Chemin cognitif dans le Knowledge Graph**")
    st.markdown(ui.path_html(ctx.graph.shot_path(int(r.shot_id))), unsafe_allow_html=True)

    b1, b2 = st.columns(2)
    if b1.button("Simuler ce tir dans xG Lab →", type="primary", width="stretch"):
        ss.lab_from_shot = int(r.shot_id)
        st.switch_page("views/xg_lab.py")
    if b2.button("Explorer le joueur dans le graphe →", width="stretch"):
        ss.kg_focus = ("Player", r.player)
        st.switch_page("views/knowledge.py")

# --------------------------------------------------------- zones ---------- #
ui.section("Z", "Profil de zones", "part des tirs et xG moyen, sélection vs échantillon complet")
zones = ["Six-yard box", "Central box", "Wide box", "Edge of box", "Wide channel", "Long range"]
sel = df.groupby("zone").agg(n=("xG", "size"), avg=("xG", "mean")).reindex(zones).fillna(0)
ref = shots.groupby("zone").agg(n=("xG", "size"), avg=("xG", "mean")).reindex(zones).fillna(0)
c1, c2 = st.columns(2)
with c1:
    fig = go.Figure()
    fig.add_trace(go.Bar(y=zones, x=sel.n / sel.n.sum(), name="Sélection", orientation="h",
                         marker=dict(color=ui.EMERALD, cornerradius=4),
                         hovertemplate="%{y}<br>%{x:.1%} des tirs<extra>Sélection</extra>"))
    fig.add_trace(go.Bar(y=zones, x=ref.n / ref.n.sum(), name="Échantillon", orientation="h",
                         marker=dict(color=ui.NEUTRAL, cornerradius=4),
                         hovertemplate="%{y}<br>%{x:.1%} des tirs<extra>Échantillon</extra>"))
    fig.update_layout(height=300, barmode="group", bargroupgap=0.1, xaxis_tickformat=".0%",
                      title=dict(text="Part des tirs", font=dict(size=13)), yaxis_autorange="reversed")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
with c2:
    fig = go.Figure()
    fig.add_trace(go.Bar(y=zones, x=sel.avg, name="Sélection", orientation="h",
                         marker=dict(color=ui.EMERALD, cornerradius=4),
                         hovertemplate="%{y}<br>xG moyen %{x:.3f}<extra>Sélection</extra>"))
    fig.add_trace(go.Bar(y=zones, x=ref.avg, name="Échantillon", orientation="h",
                         marker=dict(color=ui.NEUTRAL, cornerradius=4),
                         hovertemplate="%{y}<br>xG moyen %{x:.3f}<extra>Échantillon</extra>"))
    fig.update_layout(height=300, barmode="group", bargroupgap=0.1,
                      title=dict(text="xG moyen par tir", font=dict(size=13)), yaxis_autorange="reversed")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

ui.footer("Zones : 6 m, surface centrale (|décalage| ≤ 9,16 m), surface excentrée, entrée de surface (≤ 25 m), "
          "couloir excentré, frappe lointaine. Les données Understat ne contiennent pas de tracking : "
          "positions des défenseurs et pressing ne sont pas modélisés.")
