"""04 — Cognitive Knowledge Explorer (Membre 3 · Knowledge Graph Engineer)."""
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import force_graph, ui
from core.graph_service import (NODE_TYPES, PARTNERS_CYPHER, PROFILE_CYPHER, QUERIES, QUERY_BY_KEY,
                                compare_results)

ctx = st.session_state["ctx"]
shots, graph = ctx.shots, ctx.graph
ss = st.session_state
backend = "Neo4j" if graph.name == "neo4j" else "Graphe en mémoire (NetworkX)"
team_filter = None if ss.f_team == "Toutes les équipes" else ss.f_team

node_stats, rel_stats = graph.stats()
ui.hero("04 — COGNITIVE KNOWLEDGE EXPLORER", "Naviguer dans la connaissance footballistique",
        "Joueurs, équipes, matchs, tirs, zones et situations reliés dans un seul graphe, "
        "interrogeable sans écrire de Cypher",
        [(f"Back-end : {backend}", "on" if graph.name == "neo4j" else "warn"),
         (f"{int(node_stats['count'].sum()):,} nœuds", ""), (f"{int(rel_stats['count'].sum()):,} relations", ""),
         (f"{len(node_stats)} types de nœuds · {len(rel_stats)} types de relations", "")], visual="graph")

# ------------------------------------------------- schéma du graphe ------- #
with st.expander("Schéma du Knowledge Graph · 6 types de nœuds, 7 relations", expanded=True):
    c1, c2 = st.columns([1.6, 1])
    with c1:
        counts = dict(zip(node_stats["label"], node_stats["count"]))
        rcounts = dict(zip(rel_stats["type"], rel_stats["count"]))
        pos = {"Team": (90, 70), "Player": (250, 170), "Shot": (470, 170), "Match": (690, 60),
               "Zone": (720, 170), "Situation": (690, 280)}
        edges = [("Player", "Team", "PLAYS_FOR", -30), ("Player", "Shot", "TAKES_SHOT", -40),
                 ("Player", "Shot", "ASSISTS", 40), ("Shot", "Match", "OCCURS_IN", -20),
                 ("Shot", "Zone", "LOCATED_IN", 0), ("Shot", "Situation", "HAS_SITUATION", 20),
                 ("Team", "Match", "PLAYED_IN", -60)]
        svg = ['<svg viewBox="0 0 800 330" width="100%" style="display:block">',
               '<defs><filter id="sg"><feGaussianBlur stdDeviation="5" result="b"/><feMerge><feMergeNode in="b"/>'
               '<feMergeNode in="SourceGraphic"/></feMerge></filter>'
               '<marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
               '<path d="M0 0 L10 5 L0 10 z" fill="#10B981"/></marker></defs>']
        for i, (a_, b_, r, bend) in enumerate(edges):
            (x0, y0), (x1, y1) = pos[a_], pos[b_]
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2 + bend
            path = f"M{x0},{y0} Q{mx},{my} {x1},{y1}"
            lx, ly = (x0 + 2 * mx + x1) / 4, (y0 + 2 * my + y1) / 4
            svg.append(f'<path d="{path}" fill="none" stroke="#1E3A30" stroke-width="2"/>')
            svg.append(f'<path d="{path}" fill="none" stroke="#10B981" stroke-width="2" stroke-dasharray="4 10" '
                       f'style="animation:dash {1.2 + i * .15:.2f}s linear infinite" marker-end="url(#ar)"/>')
            svg.append(f'<rect x="{lx - 52}" y="{ly - 11}" width="104" height="20" rx="10" fill="#0A0F14" '
                       f'stroke="rgba(16,185,129,.35)"/><text x="{lx}" y="{ly + 3}" text-anchor="middle" '
                       f'font-family="JetBrains Mono" font-size="9.5" fill="#8EF0C9">:{r} · {rcounts.get(r, 0):,}</text>')
        for n, (x, y) in pos.items():
            col = ui.NODE_COLORS[n]
            svg.append(f'<circle cx="{x}" cy="{y}" r="34" fill="{col}" opacity=".12"><animate attributeName="r" '
                       f'values="30;40;30" dur="3s" repeatCount="indefinite"/></circle>'
                       f'<circle cx="{x}" cy="{y}" r="27" fill="#0F1620" stroke="{col}" stroke-width="2.5" filter="url(#sg)"/>'
                       f'<text x="{x}" y="{y - 1}" text-anchor="middle" font-family="Space Grotesk" font-weight="700" '
                       f'font-size="11.5" fill="#E6EDF3">{n}</text><text x="{x}" y="{y + 13}" text-anchor="middle" '
                       f'font-family="JetBrains Mono" font-size="9.5" fill="{col}">{counts.get(n, 0):,}</text>')
        svg.append("</svg>")
        st.markdown("".join(svg), unsafe_allow_html=True)
    with c2:
        st.dataframe(rel_stats.rename(columns={"type": "Relation", "count": "Nombre"}),
                     hide_index=True, width="stretch", height=290)

tab1, tab2, tab3 = st.tabs(["Niveau 1 · Explorer les entités", "Niveau 2 · Questions cognitives",
                            "Niveau 3 · Expliquer & valider"])

# =========================================================================== #
# Niveau 1 — exploration
# =========================================================================== #
with tab1:
    focus = ss.pop("kg_focus", None)
    if focus:
        ss.kg_type = {"Player": "Joueur", "Team": "Équipe"}.get(focus[0], "Joueur")
        ss.kg_entity_Joueur = focus[1] if focus[0] == "Player" else ss.get("kg_entity_Joueur")
    ss.setdefault("kg_type", "Joueur")
    c = st.columns([1, 2, 1])
    etype = c[0].radio("Type d'entité", ["Joueur", "Équipe", "Match", "Tir"], key="kg_type", horizontal=False)
    pool = ui.apply_filters(shots, use_player=False)
    pool = pool if len(pool) else shots
    if etype == "Joueur":
        options = (pool.groupby("player").xG.sum().sort_values(ascending=False).index.tolist())
        default = ss.f_player if ss.f_player in options else options[0]
        if ss.get("kg_entity_Joueur") not in options:
            ss.kg_entity_Joueur = default
        name = c[1].selectbox("Joueur", options, key="kg_entity_Joueur")
        label, key = "Player", name
    elif etype == "Équipe":
        options = sorted(shots.team.unique())
        name = c[1].selectbox("Équipe", options, index=options.index(team_filter) if team_filter else 0)
        label, key = "Team", name
    elif etype == "Match":
        fx = ctx.fixtures
        if team_filter:
            fx = fx[(fx.home_team == team_filter) | (fx.away_team == team_filter)]
        labels = {r.match_id: f"{r.home_team} – {r.away_team} · {pd.Timestamp(r.date):%d %b}" for r in fx.itertuples()}
        mid = c[1].selectbox("Match", list(labels), format_func=labels.get)
        label, key, name = "Match", int(mid), labels[mid]
    else:
        ids = pool.sort_values("xG", ascending=False).shot_id.tolist()
        cur = ss.selected_shot if ss.selected_shot in ids else ids[0]
        sid = c[1].selectbox("Tir", ids, index=ids.index(cur),
                             format_func=lambda i: f"#{i} · {shots.loc[shots.shot_id == i, 'player'].iloc[0]} · "
                                                   f"xG {shots.loc[shots.shot_id == i, 'xG'].iloc[0]:.2f}")
        label, key, name = "Shot", int(sid), f"Tir #{sid}"
    max_shots = c[2].slider("Tirs affichés (top xG)", 5, 40, 15)
    live = c[2].toggle("Graphe vivant (interactif)", value=True,
                       help="Simulation de forces : glissez les nœuds, survolez pour voir le voisinage, molette pour zoomer.")

    try:
        sub = graph.ego(label, key, max_shots=max_shots)
    except Exception:  # Neo4j : repli sur le graphe local pour le rendu
        sub = graph.fallback.ego(label, key, max_shots=max_shots)

    left, right = st.columns([1.55, 1])
    with left:
        center = f"{label}:{key}"
        if live:
            force_graph.render(sub, center, height=600)
        else:
            # disposition concentrique : centre -> voisins directs -> contexte (lisible en soutenance)
            und = nx.Graph(sub)
            hops = nx.single_source_shortest_path_length(und, center) if center in und else {}
            order = {lab: i for i, lab in enumerate(["Team", "Player", "Shot", "Match", "Zone", "Situation"])}
            rings = [[n for n, h in hops.items() if h == k] for k in range(max(hops.values(), default=0) + 1)]
            rings = [sorted(r, key=lambda n: (order.get(sub.nodes[n]["label"], 9), -sub.nodes[n].get("xG", 0)))
                     for r in rings if r]
            lay = {}
            for k, ring in enumerate(rings):
                radius = [0, 1.0, 1.9, 2.6][min(k, 3)]
                for i, n in enumerate(ring):
                    a = 2 * np.pi * i / max(len(ring), 1) + (0.3 * k)
                    lay[n] = (radius * np.cos(a), radius * np.sin(a))
            fig = go.Figure()
            ex, ey, mx, my, mt = [], [], [], [], []
            for u, v, d in sub.edges(data=True):
                (x0, y0), (x1, y1) = lay[u], lay[v]
                ex += [x0, x1, None]; ey += [y0, y1, None]
                mx.append((x0 + x1) / 2); my.append((y0 + y1) / 2)
                mt.append(f"{sub.nodes[u].get('name')} <b>─[:{d['type']}]→</b> {sub.nodes[v].get('name')}")
            fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#2A3B4C", width=1), hoverinfo="skip",
                                     showlegend=False))
            fig.add_trace(go.Scatter(x=mx, y=my, mode="markers", marker=dict(size=7, color="rgba(0,0,0,0)"),
                                     hovertemplate="%{text}<extra></extra>", text=mt, showlegend=False))
            for lab in NODE_TYPES:
                ns = [n for n, d in sub.nodes(data=True) if d.get("label") == lab]
                if not ns:
                    continue
                sizes, hov, txt = [], [], []
                for n in ns:
                    d = sub.nodes[n]
                    big = n == center
                    if lab == "Shot":
                        sizes.append(10 + 40 * d.get("xG", 0) + (14 if big else 0))
                        hov.append(f"<b>{d['name']}</b><br>xG {d.get('xG', 0):.2f} · {d.get('result')}<br>"
                                   f"{d.get('minute')}' · {d.get('shotType')} · {d.get('distance')} m")
                        txt.append("")
                    else:
                        sizes.append(40 if big else {"Team": 30, "Player": 22, "Match": 18}.get(lab, 20))
                        hov.append(f"<b>{d.get('name')}</b><br>{lab} · {sub.degree(n)} relations visibles")
                        txt.append(f"<b>{d.get('name')}</b>" if big else (d.get("name") if lab != "Match" else ""))
                fig.add_trace(go.Scatter(
                    x=[lay[n][0] for n in ns], y=[lay[n][1] for n in ns], mode="markers+text", name=lab,
                    text=txt, textposition="top center", textfont=dict(size=10, color=ui.TEXT),
                    marker=dict(size=sizes, color=ui.NODE_COLORS[lab], symbol=ui.NODE_SYMBOLS[lab],
                                opacity=0.95, line=dict(color=ui.BG, width=1.5)),
                    hovertemplate="%{customdata}<extra></extra>", customdata=hov))
            fig.update_layout(height=600, xaxis=dict(visible=False, range=[-3.2, 3.2]),
                              yaxis=dict(visible=False, range=[-3, 3], scaleanchor="x"),
                              legend=dict(orientation="h", y=-0.02, x=0), hovermode="closest")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption(f"{sub.number_of_nodes()} nœuds · {sub.number_of_edges()} relations affichées. "
                   "Survolez un nœud ou le milieu d'une arête pour voir la relation. "
                   "Tous les nœuds et arêtes proviennent du graphe chargé.")

    with right:
        rels = pd.Series([d["type"] for *_, d in sub.edges(data=True)]).value_counts()
        if label == "Player":
            prof, partners = graph.player_profile(name)
            k = st.columns(3)
            ui.kpi(k[0], "Tirs", f"{prof.get('shots', 0)}", f"{prof.get('goals', 0)} buts")
            ui.kpi(k[1], "xG", f"{prof.get('xG', 0):.1f}", f"<b>{prof.get('goals', 0) - prof.get('xG', 0):+.1f}</b> buts−xG")
            ui.kpi(k[2], "xA", f"{prof.get('xA', 0):.1f}", f"{prof.get('key_passes', 0)} passes clés")
            team_rank = (shots[shots.team == prof.get("team")].groupby("player").xG.sum().rank(ascending=False))
            st.caption(f"{prof.get('team')} · rang xG dans l'équipe : **{int(team_rank.get(name, 0))}** / {len(team_rank)}")
            st.markdown("**Duos créateur → finisseur**")
            if partners.empty:
                st.caption("Aucune relation ASSISTS impliquant ce joueur.")
            else:
                pt = partners.copy()
                pt["duo"] = pt.creator + " → " + pt.finisher
                pt = pt.iloc[::-1]
                fig = go.Figure(go.Bar(
                    x=pt.xG, y=pt.duo, orientation="h",
                    marker=dict(color=[ui.EMERALD if f == name else ui.BLUE for f in pt.finisher], cornerradius=4),
                    customdata=np.stack([pt.chances, pt.goals], axis=1),
                    hovertemplate="%{y}<br>%{customdata[0]} occasions · %{x:.2f} xG · %{customdata[1]} buts<extra></extra>"))
                fig.update_layout(height=40 + 32 * len(pt), showlegend=False, xaxis_title="xG des occasions créées",
                                  margin=dict(l=0, r=10, t=4, b=30))
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
                st.caption("Vert : le joueur finit l'action · Bleu : le joueur sert un coéquipier.")
            with st.popover("Voir le Cypher de ce profil", width="stretch"):
                st.code(PROFILE_CYPHER, language="cypher")
                st.code(PARTNERS_CYPHER, language="cypher")
        elif label == "Shot":
            r = shots[shots.shot_id == key].iloc[0]
            st.markdown("**Chemin cognitif du tir**")
            st.markdown(ui.path_html(graph.shot_path(key)), unsafe_allow_html=True)
            k = st.columns(2)
            ui.kpi(k[0], "xG", f"{r.xG:.2f}", r.result)
            ui.kpi(k[1], "Distance", f"{r.distance:.1f} m", f"angle {r.angle:.0f}°")
            if st.button("Simuler ce tir dans xG Lab →", type="primary", width="stretch"):
                ss.lab_from_shot = int(key); ss.selected_shot = int(key)
                st.switch_page("views/xg_lab.py")
        else:
            d = shots[shots.team == key] if label == "Team" else shots[shots.match_id == key]
            k = st.columns(3)
            ui.kpi(k[0], "Tirs", f"{len(d)}")
            ui.kpi(k[1], "xG", f"{d.xG.sum():.1f}")
            ui.kpi(k[2], "Buts", f"{int(d.is_goal.sum())}")
            if label == "Match":
                per = d.groupby("team").agg(tirs=("xG", "size"), xG=("xG", "sum"), buts=("is_goal", "sum")).round(2)
                st.dataframe(per, width="stretch")
        st.markdown("**Relations visibles autour de l'entité**")
        st.dataframe(rels.rename_axis("Relation").reset_index(name="Nombre"), hide_index=True,
                     width="stretch")
        prop = "shot_id" if label == "Shot" else "match_id" if label == "Match" else "name"
        val = key if label in ("Shot", "Match") else f"'{key}'"
        st.code(f"MATCH (c:{label} {{{prop}: {val}}})-[r]-(n)\n"
                f"OPTIONAL MATCH (n:Shot)-[r2]->(ctx)\nRETURN c, r, n, r2, ctx", language="cypher")

# =========================================================================== #
# Niveau 2 — questions cognitives
# =========================================================================== #
with tab2:
    st.markdown("Choisissez une question : l'application exécute la requête Cypher correspondante sur le graphe. "
                f"Filtre d'équipe actif : **{team_filter or 'aucun'}**.")
    qkey = st.radio("Question cognitive", [q.key for q in QUERIES], horizontal=True, key="kg_query",
                    format_func=lambda k: f"{QUERIES.index(QUERY_BY_KEY[k]) + 1}. {QUERY_BY_KEY[k].title}")
    q = QUERY_BY_KEY[qkey]
    limit = st.slider("Nombre de résultats (LIMIT)", 3, 20, 10, key="kg_limit")
    result = graph.run_query(q.key, team_filter, limit)
    ss.kg_last = (q.key, team_filter, limit)

    st.markdown(f"#### {q.question}")
    left, right = st.columns([1, 1.15])
    with left:
        st.dataframe(result, hide_index=True, width="stretch", height=min(38 + 35 * len(result), 420))
    with right:
        d = result.iloc[::-1]
        hl = ss.f_player if q.label in ("player", "assister") else team_filter
        colors = [ui.EMERALD if hl in (None, "Tous les joueurs") or v == hl else ui.EMERALD_DIM for v in d[q.label]]
        fig = go.Figure(go.Bar(x=d[q.measure], y=d[q.label], orientation="h",
                               marker=dict(color=colors, cornerradius=4),
                               text=[f"{v:.3g}" for v in d[q.measure]], textposition="outside",
                               textfont=dict(color=ui.MUTED, size=11),
                               hovertemplate="<b>%{y}</b><br>" + q.measure + " : %{x}<extra></extra>"))
        fig.update_layout(height=min(60 + 34 * len(d), 440), xaxis_title=q.measure, showlegend=False,
                          xaxis_range=[0, d[q.measure].max() * 1.2])
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    ui.insight(q.explanation, f"Requête {QUERIES.index(q) + 1}/5 · back-end : {backend}")
    with st.expander("Voir la requête Cypher exécutée"):
        st.code(q.cypher, language="cypher")
        st.caption(f"Paramètres : $team = {team_filter!r}, $limit = {limit}")

# =========================================================================== #
# Niveau 3 — expliquer et valider (Cypher vs Pandas)
# =========================================================================== #
with tab3:
    qkey, team_v, limit = ss.get("kg_last", (QUERIES[0].key, team_filter, 10))
    q = QUERY_BY_KEY[qkey]
    st.markdown(f"#### Validation croisée · {q.title}")
    st.markdown("La même question est résolue **deux fois, par deux méthodes indépendantes** : "
                "un parcours du graphe (Cypher sur Neo4j, ou parcours NetworkX) et un calcul statistique "
                "Pandas sur la table des tirs. Si les résultats coïncident, le graphe a été construit correctement : "
                "il n'est pas seulement esthétique.")
    df = shots if team_v is None else shots[shots.team == team_v]
    g_res = graph.run_query(q.key, team_v, limit)
    p_res = q.pandas_fn(df, limit)
    ok, msg = compare_results(g_res, p_res, q.label)
    if ok:
        st.success(f"Résultats identiques : {msg}", icon="✅")
    else:
        st.error(f"Divergence détectée : {msg}. Vérifier l'import des relations dans le graphe.", icon="⚠️")
    a, b = st.columns(2)
    with a:
        st.markdown(f"**Graphe** · {backend}")
        st.code(q.cypher, language="cypher")
        st.dataframe(g_res, hide_index=True, width="stretch")
    with b:
        st.markdown("**Pandas** · table `football_shots`")
        st.code(q.pandas_code, language="python")
        st.dataframe(p_res, hide_index=True, width="stretch")

    st.markdown("##### Les 5 requêtes en un coup d'œil")
    rows = []
    for qq in QUERIES:
        okk, m = compare_results(graph.run_query(qq.key, team_v, limit), qq.pandas_fn(df, limit), qq.label)
        rows.append({"#": QUERIES.index(qq) + 1, "Question": qq.title, "Mesure": qq.measure,
                     "Graphe = Pandas": "✅" if okk else "⚠️", "Détail": m})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

ui.footer("Les relations affichées correspondent aux faits importés dans le graphe (aucune relation inférée). "
          "Les zones sont dérivées des coordonnées du tir ; ASSISTS provient du champ player_assisted d'Understat.")
