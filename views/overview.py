"""01 — Football Intelligence Overview."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import ui

ctx = st.session_state["ctx"]
shots = ctx.shots
df = ui.apply_filters(shots)
team = st.session_state.f_team

ui.hero("01 — OVERVIEW", "Performance Intelligence",
        f"Premier League 2024/25 · {ui.scope_label()} · {len(df):,} tirs analysés",
        [(f"{len(shots):,} tirs dans l'échantillon", "on"), ("3 modèles ML", ""), ("6 types de nœuds", ""),
         ("5 requêtes cognitives", ""),
         ("Données d'exemple" if ctx.source == "sample" else "Understat", "warn" if ctx.source == "sample" else "on")])

if df.empty:
    st.info("Aucun tir ne correspond aux filtres. Élargissez la sélection dans le panneau latéral.")
    st.stop()

# ---------------------------------------------------------------- KPI ------- #
goals, xg = int(df.is_goal.sum()), df.xG.sum()
league_xg_shot = shots.xG.mean()
per = (df.sort_values("date").groupby("match_id", sort=False)
       .agg(n=("xG", "size"), xg=("xG", "sum"), g=("is_goal", "sum"), big=("xG", lambda v: (v >= 0.3).sum())))
roll = lambda v: v.rolling(5, min_periods=1).mean()
c = st.columns(6)
ui.kpi(c[0], "Tirs", f"{len(df):,}", f"{len(df) / max(df.match_id.nunique(), 1):.1f} par match", spark=roll(per.n))
ui.kpi(c[1], "xG cumulé", f"{xg:.1f}", "somme des probabilités", spark=per.xg.cumsum())
delta = df.xG.mean() - league_xg_shot
ui.kpi(c[2], "xG moyen / tir", f"{df.xG.mean():.3f}",
       f"<b class='{'' if delta >= 0 else 'neg'}'>{delta:+.3f}</b> vs échantillon" if team != "Toutes les équipes"
       else "qualité moyenne", spark=roll(per.xg / per.n))
ui.kpi(c[3], "Buts", f"{goals}", f"<b class='{'' if goals >= xg else 'neg'}'>{goals - xg:+.1f}</b> vs xG",
       spark=per.g.cumsum())
ui.kpi(c[4], "Conversion", f"{goals / len(df):.1%}", "buts / tirs", spark=roll(per.g / per.n))
ui.kpi(c[5], "Big chances", f"{int((df.xG >= 0.3).sum())}", "tirs avec xG ≥ 0,30", spark=per.big.cumsum())

# ------------------------------------------------- ADN offensif ------------ #
all_t = shots[shots.situation.isin(st.session_state.f_situations or shots.situation.unique())]
def team_dna(d):
    m = max(d.match_id.nunique(), 1)
    return pd.Series({
        "Volume<br>(tirs/match)": len(d) / m,
        "Qualité<br>(xG/tir)": d.xG.mean(),
        "Big chances<br>/match": (d.xG >= 0.3).sum() / m,
        "Finition<br>(buts−xG)/match": (d.is_goal.sum() - d.xG.sum()) / m,
        "Jeu dans l'axe<br>(% tirs surface)": d.zone.isin(["Central box", "Six-yard box"]).mean(),
        "Coups de pied<br>arrêtés (% xG)": d.loc[d.situation != "OpenPlay", "xG"].sum() / max(d.xG.sum(), 1e-9),
    })
dna = all_t.groupby("team")[["match_id", "xG", "is_goal", "zone", "situation"]].apply(team_dna)
norm = (dna - dna.min()) / (dna.max() - dna.min()).replace(0, 1) * 80 + 20
focus_team = team if team != "Toutes les équipes" else dna["Qualité<br>(xG/tir)"].idxmax()
axes = list(dna.columns) + [dna.columns[0]]

# ------------------------------------------------- Carte + distribution ---- #
left, right = st.columns([1.1, 1])
with left:
    ui.section("A", "Shot Intelligence Map", "xG view · couleur et taille = xG · contour blanc = but")
    fig = ui.pitch_figure(height=560)
    ui.add_shots_xg(fig, df)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

with right:
    ui.section("B", "ADN offensif", f"{focus_team} vs moyenne des équipes · score 20-100")
    fig = go.Figure()
    mean_row = (dna.mean() - dna.min()) / (dna.max() - dna.min()).replace(0, 1) * 80 + 20
    fig.add_trace(go.Scatterpolar(r=list(mean_row) + [mean_row.iloc[0]], theta=axes, name="Moyenne",
                                  line=dict(color=ui.MUTED, width=1.5, dash="dot"), fill="toself",
                                  fillcolor="rgba(139,155,171,.08)", hovertemplate="%{theta}<br>%{r:.0f}<extra>Moyenne</extra>"))
    vals = norm.loc[focus_team]
    raw = dna.loc[focus_team]
    fig.add_trace(go.Scatterpolar(r=list(vals) + [vals.iloc[0]], theta=axes, name=focus_team,
                                  line=dict(color=ui.EMERALD, width=2.5), fill="toself",
                                  fillcolor="rgba(16,185,129,.28)", marker=dict(size=7, color=ui.EMERALD),
                                  customdata=list(raw) + [raw.iloc[0]],
                                  hovertemplate="%{theta}<br>score %{r:.0f} · valeur %{customdata:.3f}<extra>" + focus_team + "</extra>"))
    fig.update_layout(height=330, polar=dict(bgcolor="rgba(0,0,0,0)",
                                             radialaxis=dict(range=[0, 100], showticklabels=False, gridcolor=ui.GRID,
                                                             linecolor=ui.GRID),
                                             angularaxis=dict(gridcolor=ui.GRID, linecolor=ui.GRID,
                                                              tickfont=dict(size=10, color=ui.MUTED))),
                      legend=dict(orientation="h", y=-0.08, x=0.25), margin=dict(l=60, r=60, t=20, b=20))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    tdf = shots[shots.team == focus_team]
    bp = tdf.groupby("player").xG.sum().idxmax()
    duo = (tdf.dropna(subset=["player_assisted"]).groupby(["player_assisted", "player"]).xG.sum().idxmax())
    fz = tdf.groupby("zone").xG.sum().idxmax()
    best_m = tdf.groupby("opponent").xG.sum().idxmax()
    ui.facts([("Moteur offensif", bp), ("Duo phare", f"{duo[0].split()[-1]} → {duo[1].split()[-1]}"),
              ("Zone favorite", fz), ("xG/tir", f"{tdf.xG.mean():.3f}"),
              ("Rang qualité", f"{int(dna['Qualité<br>(xG/tir)'].rank(ascending=False)[focus_team])} / {len(dna)}"),
              ("Victime préférée", best_m)], cols=3)

left, right = st.columns([1, 1])
with left:
    ui.section("C", "Distribution du xG", "combien de tirs, à quel niveau de qualité")
    hist = go.Figure(go.Histogram(x=df.xG, xbins=dict(start=0, end=1, size=0.04), marker=dict(
        color=ui.EMERALD, line=dict(color=ui.BG, width=2), cornerradius=3), hovertemplate="xG %{x}<br>%{y} tirs<extra></extra>"))
    hist.add_vline(x=df.xG.mean(), line=dict(color=ui.TEXT, dash="dot", width=1.2),
                   annotation_text=f"moyenne {df.xG.mean():.3f}", annotation_font=dict(color=ui.MUTED, size=11))
    hist.update_layout(height=280, bargap=0.05, xaxis_range=[0, min(1, df.xG.max() + 0.05)],
                       xaxis_title="xG du tir", yaxis_title="Tirs", showlegend=False)
    st.plotly_chart(hist, width="stretch", config={"displayModeBar": False})

with right:
    ui.section("D", "Insights", "calculés sur la sélection courante")
    zone = df.groupby("zone").agg(n=("xG", "size"), xg=("xG", "sum"), avg=("xG", "mean"))
    central = zone.loc[zone.index.isin(["Central box", "Six-yard box"])]
    share_xg = central.xg.sum() / zone.xg.sum()
    share_n = central.n.sum() / zone.n.sum()
    ui.insight(f"<b>{share_xg:.0%}</b> du xG provient de l'axe de la surface (6 m + surface centrale) "
               f"alors que ces zones ne représentent que <b>{share_n:.0%}</b> des tirs.",
               "Source : zones dérivées des coordonnées X/Y · méthode : somme xG par zone")
    far = df[df.distance > 20]
    if len(far):
        ui.insight(f"Les tirs de plus de 20 m ({len(far)} tirs) valent en moyenne <b>{far.xG.mean():.3f}</b> xG, "
                   f"soit {df[df.distance <= 12].xG.mean() / max(far.xG.mean(), 1e-6):.0f}× moins que les tirs à moins de 12 m.",
                   "Méthode : xG moyen par tranche de distance")
    by_p = df.groupby("player").agg(g=("is_goal", "sum"), x=("xG", "sum"))
    by_p["d"] = by_p.g - by_p.x
    top = by_p.sort_values("d").iloc[-1]
    ui.insight(f"<b>{top.name}</b> sur-performe son xG de <b>{top.d:+.1f}</b> buts "
               f"({int(top.g)} buts pour {top.x:.1f} xG). À interpréter avec prudence : variance élevée.",
               "Méthode : buts − xG cumulé par joueur")

# -------------------------------------------------- Équipes & joueurs ----- #
left, right = st.columns(2)
base = ui.apply_filters(shots, use_player=False)
base_all_teams = shots[shots.situation.isin(st.session_state.f_situations or shots.situation.unique())]
with left:
    ui.section("E", "Qualité des occasions par équipe", "xG par tir · l'équipe filtrée est en surbrillance")
    t = (base_all_teams.groupby("team").agg(xg_shot=("xG", "mean"), shots=("xG", "size"), xg=("xG", "sum"),
                                            goals=("is_goal", "sum"))
         .sort_values("xg_shot"))
    colors = [ui.EMERALD if (team in ("Toutes les équipes", n)) else ui.NEUTRAL for n in t.index]
    fig = go.Figure(go.Bar(x=t.xg_shot, y=t.index, orientation="h", marker=dict(color=colors, cornerradius=4),
                           text=[f"{v:.3f}" for v in t.xg_shot], textposition="outside",
                           textfont=dict(color=ui.MUTED, size=11),
                           customdata=np.stack([t.shots, t.xg, t.goals], axis=1),
                           hovertemplate="<b>%{y}</b><br>xG/tir %{x:.3f}<br>%{customdata[0]} tirs · "
                                         "%{customdata[1]:.1f} xG · %{customdata[2]} buts<extra></extra>"))
    fig.update_layout(height=330, xaxis_title="xG moyen par tir", showlegend=False,
                      xaxis_range=[0, t.xg_shot.max() * 1.18])
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

with right:
    ui.section("F", "Meilleurs joueurs", "xG cumulé vs buts réels")
    p = (base.groupby(["player", "team"]).agg(xg=("xG", "sum"), goals=("is_goal", "sum"), n=("xG", "size"))
         .reset_index().sort_values("xg", ascending=False).head(10).iloc[::-1])
    sel = st.session_state.f_player
    fig = go.Figure()
    fig.add_trace(go.Bar(x=p.xg, y=p.player, orientation="h", name="xG cumulé",
                         marker=dict(color=[ui.EMERALD if sel in ("Tous les joueurs", n) else ui.EMERALD_DIM
                                            for n in p.player], cornerradius=4),
                         customdata=np.stack([p.team, p.n], axis=1),
                         hovertemplate="<b>%{y}</b> (%{customdata[0]})<br>%{x:.1f} xG sur %{customdata[1]} tirs"
                                       "<extra></extra>"))
    fig.add_trace(go.Scatter(x=p.goals, y=p.player, mode="markers", name="Buts",
                             marker=dict(symbol="line-ns", size=18, line=dict(color=ui.TEXT, width=3)),
                             hovertemplate="%{x} buts<extra></extra>"))
    fig.update_layout(height=330, xaxis_title="Buts / xG", legend=dict(y=-0.2))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

# ---------------------------------------------------------- Tendance ------ #
ui.section("G", "Tendance des occasions", "xG cumulé match après match · l'équipe filtrée est en surbrillance")
fx = ctx.fixtures.sort_values("date")
fig = go.Figure()
order = sorted(base_all_teams.team.unique(), key=lambda n: n == team)   # équipe active dessinée en dernier
for name in order:
    d = base_all_teams[base_all_teams.team == name]
    per = d.groupby("match_id").xG.sum()
    games = fx[(fx.home_team == name) | (fx.away_team == name)]
    serie = games.match_id.map(per).fillna(0).cumsum().to_numpy()
    active = team in ("Toutes les équipes", name)
    fig.add_trace(go.Scatter(x=np.arange(1, len(serie) + 1), y=serie, mode="lines", name=name,
                             line=dict(color=ui.EMERALD if team == name else (ui.MUTED if active else ui.GRID),
                                       width=3 if team == name else 1.6),
                             hovertemplate=f"<b>{name}</b><br>Match %{{x}} · %{{y:.1f}} xG cumulé<extra></extra>"))
    if team == name or team == "Toutes les équipes":
        fig.add_annotation(x=len(serie), y=serie[-1], text=name, showarrow=False, xanchor="left", xshift=6,
                           font=dict(size=11, color=ui.TEXT if team == name else ui.MUTED))
fig.update_layout(height=320, xaxis_title="Match joué", yaxis_title="xG cumulé", showlegend=False,
                  hovermode="closest", margin=dict(r=130))
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

with st.expander("Voir les données (table)"):
    st.dataframe(df[["shot_id", "date", "team", "opponent", "player", "minute", "situation", "shotType",
                     "zone", "distance", "xG", "result"]].round({"distance": 1, "xG": 3}), width="stretch", hide_index=True)

ui.footer("Chaque indicateur est calculé à partir de la table des tirs (une ligne = un tir). "
          "xG = probabilité qu'un tir devienne un but selon la source (Understat). "
          "Les tendances ne prouvent pas de lien causal.")
