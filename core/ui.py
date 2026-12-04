"""Système visuel commun : couleurs, CSS, composants, terrain, filtres globaux.

Toutes les pages importent ce module : mêmes couleurs, mêmes cartes KPI,
même terrain, mêmes filtres. Une seule source de vérité visuelle.
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ---- Palette (validée daltonisme sur la surface sombre) -------------------- #
BG = "#0A0F14"
SURFACE = "#0F1620"
SURFACE_2 = "#152230"
GRID = "#1E2C3A"
TEXT = "#E6EDF3"
MUTED = "#8B9BAB"
EMERALD = "#10B981"
EMERALD_DIM = "#0B5E47"
BLUE = "#338CED"
ORANGE = "#E76624"
NEUTRAL = "#4B5B6B"

RESULT_COLORS = {"But": EMERALD, "Arrêté": BLUE, "Non cadré / contré": ORANGE}
RESULT_SYMBOLS = {"But": "star", "Arrêté": "circle", "Non cadré / contré": "x-thin-open"}
# Rampe séquentielle émeraude (une seule teinte, sombre -> clair) pour le xG
XG_SCALE = [[0.0, "#0E2A22"], [0.25, "#0B5E47"], [0.5, "#0E8F68"], [0.75, "#10B981"], [1.0, "#8EF0C9"]]
NODE_COLORS = {"Player": EMERALD, "Team": "#E6EDF3", "Match": BLUE, "Shot": "#8EF0C9",
               "Zone": ORANGE, "Situation": "#B9A6F5"}
NODE_SYMBOLS = {"Player": "circle", "Team": "hexagon", "Match": "square", "Shot": "circle",
                "Zone": "diamond", "Situation": "triangle-up"}

pio.templates["fca"] = go.layout.Template(layout=go.Layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, system-ui, sans-serif", color=TEXT, size=13),
    colorway=[EMERALD, BLUE, ORANGE],
    xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickcolor=GRID),
    yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickcolor=GRID),
    hoverlabel=dict(bgcolor=SURFACE_2, bordercolor=EMERALD, font=dict(color=TEXT)),
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.12),
    margin=dict(l=10, r=10, t=36, b=10),
))
pio.templates.default = "fca"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
:root {{ --em:{EMERALD}; --em2:#34D399; --em3:#8EF0C9; --bg:{BG}; --card:rgba(17,28,38,.62); --line:rgba(142,240,201,.10); }}
html, body, [class*="css"], .stMarkdown, .stText {{ font-family:'Inter', system-ui, sans-serif; }}
h1, h2, h3, h4 {{ font-family:'Space Grotesk','Inter',sans-serif !important; }}

/* ---------- fond : halos + grille tactique ---------- */
[data-testid="stAppViewContainer"] {{
  background:
    radial-gradient(900px 500px at 85% -10%, rgba(16,185,129,.16), transparent 60%),
    radial-gradient(700px 500px at -10% 30%, rgba(51,140,237,.08), transparent 60%),
    linear-gradient(rgba(142,240,201,.025) 1px, transparent 1px) 0 0/48px 48px,
    linear-gradient(90deg, rgba(142,240,201,.025) 1px, transparent 1px) 0 0/48px 48px,
    {BG};
}}
[data-testid="stHeader"] {{ background:transparent; }}
.block-container {{ padding-top:1.4rem; max-width:1440px; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{ background:linear-gradient(180deg,#07110D 0%,#0A0F14 55%,#0A0F14 100%);
  border-right:1px solid var(--line); }}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {{ border-radius:10px; transition:all .2s; }}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {{ background:rgba(16,185,129,.10); transform:translateX(3px); }}
section[data-testid="stSidebar"] a[aria-current="page"] {{ background:linear-gradient(90deg,rgba(16,185,129,.28),rgba(16,185,129,.04)) !important;
  box-shadow:inset 3px 0 0 var(--em); }}
.fca-brand {{ display:flex; gap:.75rem; align-items:center; margin:.2rem 0 1rem 0; }}
.fca-logo {{ width:42px; height:42px; border-radius:12px; display:grid; place-items:center; position:relative;
  background:conic-gradient(from 0deg,#065F46,#10B981,#8EF0C9,#10B981,#065F46); animation:spin 8s linear infinite; }}
.fca-logo:after {{ content:"⚽"; position:absolute; inset:3px; border-radius:10px; background:#07110D; display:grid;
  place-items:center; font-size:1.15rem; animation:spin 8s linear infinite reverse; }}
.fca-brand b {{ font-family:'Space Grotesk'; letter-spacing:.16em; font-size:.85rem; color:{TEXT}; display:block; }}
.fca-brand span {{ letter-spacing:.14em; font-size:.62rem; color:var(--em); }}
.fca-live {{ display:inline-flex; align-items:center; gap:.4rem; font:600 .66rem 'JetBrains Mono'; color:var(--em3);
  letter-spacing:.14em; }}
.fca-live i {{ width:7px; height:7px; border-radius:50%; background:var(--em); box-shadow:0 0 0 0 rgba(16,185,129,.7);
  animation:ping 1.8s infinite; display:inline-block; }}

/* ---------- animations ---------- */
@keyframes spin {{ to {{ transform:rotate(360deg); }} }}
@keyframes ping {{ 0% {{ box-shadow:0 0 0 0 rgba(16,185,129,.7); }} 80%,100% {{ box-shadow:0 0 0 10px rgba(16,185,129,0); }} }}
@keyframes fadeUp {{ from {{ opacity:0; transform:translateY(14px); }} to {{ opacity:1; transform:none; }} }}
@keyframes sweep {{ from {{ transform:rotate(0deg); }} to {{ transform:rotate(360deg); }} }}
@keyframes pulse {{ 0%,100% {{ r:2.2; opacity:.9; }} 50% {{ r:4.2; opacity:.35; }} }}
@keyframes dash {{ to {{ stroke-dashoffset:-40; }} }}
@keyframes shimmer {{ 0% {{ background-position:-200% 0; }} 100% {{ background-position:200% 0; }} }}
@keyframes glow {{ 0%,100% {{ text-shadow:0 0 18px rgba(16,185,129,.35); }} 50% {{ text-shadow:0 0 34px rgba(16,185,129,.75); }} }}

/* ---------- hero ---------- */
.fca-hero {{ position:relative; overflow:hidden; border:1px solid var(--line); border-radius:22px;
  padding:1.5rem 1.8rem; margin-bottom:1.1rem; animation:fadeUp .6s ease both; min-height:170px;
  background:linear-gradient(120deg, rgba(6,40,30,.85) 0%, rgba(10,15,20,.9) 55%), {BG}; }}
.fca-hero:before {{ content:""; position:absolute; inset:0; pointer-events:none;
  background:linear-gradient(90deg, transparent, rgba(142,240,201,.07), transparent); background-size:200% 100%;
  animation:shimmer 6s linear infinite; }}
.fca-hero .txt {{ position:relative; z-index:2; max-width:64%; }}
.fca-hero .kicker {{ color:var(--em); font:600 .72rem 'JetBrains Mono', monospace; letter-spacing:.24em; }}
.fca-hero h1 {{ margin:.3rem 0 .25rem 0; font-size:2.35rem !important; font-weight:700; letter-spacing:-.02em; line-height:1.05;
  background:linear-gradient(90deg,#FFFFFF 0%,#C9F7E4 45%,#10B981 100%); -webkit-background-clip:text; background-clip:text;
  color:transparent !important; padding:0 !important; }}
.fca-hero p {{ margin:0; color:{MUTED}; font-size:.95rem; }}
.fca-hero svg.radar {{ position:absolute; right:1.2rem; top:50%; transform:translateY(-50%); height:150px; z-index:1; opacity:.95; }}
.fca-hero .sweep {{ transform-origin:60px 60px; animation:sweep 4s linear infinite; }}
.fca-hero circle.dot {{ animation:pulse 2.4s ease-in-out infinite; }}
.fca-chip {{ display:inline-flex; align-items:center; gap:.3rem; padding:.2rem .65rem; margin:.6rem .35rem 0 0; border-radius:999px;
  border:1px solid var(--line); background:rgba(10,15,20,.55); color:{MUTED}; font-size:.74rem; backdrop-filter:blur(6px); }}
.fca-chip.on {{ border-color:rgba(16,185,129,.6); color:var(--em3); }}
.fca-chip.warn {{ border-color:#d28e05; color:#F2C14E; }}

/* ---------- KPI ---------- */
.fca-kpi {{ border:1px solid var(--line); border-radius:16px; padding:.85rem 1rem .6rem 1rem; height:100%; position:relative;
  overflow:hidden; background:linear-gradient(160deg, rgba(22,38,50,.75), rgba(12,20,28,.75)); backdrop-filter:blur(8px);
  transition:transform .25s, border-color .25s, box-shadow .25s; animation:fadeUp .6s ease both; }}
.fca-kpi:hover {{ transform:translateY(-3px); border-color:rgba(16,185,129,.55); box-shadow:0 10px 30px -12px rgba(16,185,129,.45); }}
.fca-kpi:after {{ content:""; position:absolute; left:0; right:0; top:0; height:2px;
  background:linear-gradient(90deg, transparent, var(--em), transparent); opacity:.8; }}
.fca-kpi .lbl {{ color:{MUTED}; font-size:.68rem; letter-spacing:.14em; text-transform:uppercase; }}
.fca-kpi .val {{ font-family:'Space Grotesk'; color:{TEXT}; font-size:1.85rem; font-weight:700; letter-spacing:-.02em; line-height:1.2; }}
.fca-kpi .sub {{ color:{MUTED}; font-size:.76rem; }}
.fca-kpi .sub b {{ color:var(--em2); font-weight:600; }}
.fca-kpi .sub b.neg {{ color:#F4A06B; }}
.fca-kpi svg {{ display:block; margin-top:.25rem; width:100%; height:26px; }}
div[data-testid="stHorizontalBlock"] > div:nth-child(2) .fca-kpi {{ animation-delay:.06s; }}
div[data-testid="stHorizontalBlock"] > div:nth-child(3) .fca-kpi {{ animation-delay:.12s; }}
div[data-testid="stHorizontalBlock"] > div:nth-child(4) .fca-kpi {{ animation-delay:.18s; }}
div[data-testid="stHorizontalBlock"] > div:nth-child(5) .fca-kpi {{ animation-delay:.24s; }}
div[data-testid="stHorizontalBlock"] > div:nth-child(6) .fca-kpi {{ animation-delay:.30s; }}

/* ---------- cartes & sections ---------- */
.fca-card {{ border:1px solid var(--line); border-radius:18px; padding:1rem 1.15rem; animation:fadeUp .6s ease both;
  background:linear-gradient(160deg, rgba(22,38,50,.7), rgba(12,20,28,.7)); backdrop-filter:blur(8px); }}
.fca-card h4 {{ margin:0 0 .4rem 0; font-size:1rem; color:{TEXT}; }}
.fca-section {{ display:flex; align-items:center; gap:.65rem; margin:1.3rem 0 .5rem 0; animation:fadeUp .6s ease both; }}
.fca-section .n {{ display:grid; place-items:center; width:26px; height:26px; border-radius:8px; color:#04130E;
  background:linear-gradient(135deg,#34D399,#0E8F68); font:700 .72rem 'JetBrains Mono', monospace; }}
.fca-section .t {{ font-family:'Space Grotesk'; font-weight:700; font-size:1.12rem; color:{TEXT}; white-space:nowrap; }}
.fca-section .s {{ color:{MUTED}; font-size:.8rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.fca-section:after {{ content:""; flex:1; height:1px; background:linear-gradient(90deg, var(--line), transparent); }}
.fca-insight {{ position:relative; border:1px solid var(--line); background:linear-gradient(90deg, rgba(16,185,129,.10), rgba(16,185,129,.02));
  padding:.6rem .85rem .6rem 2.4rem; border-radius:14px; margin:.45rem 0; color:{TEXT}; font-size:.9rem; animation:fadeUp .6s ease both; }}
.fca-insight:before {{ content:"✦"; position:absolute; left:.85rem; top:.55rem; color:var(--em); font-size:1rem; }}
.fca-insight small {{ color:{MUTED}; display:block; margin-top:.15rem; font-size:.72rem; }}
.fca-path {{ display:flex; flex-wrap:wrap; align-items:center; gap:.35rem; margin:.4rem 0 .6rem 0; }}
.fca-node {{ border:1px solid {GRID}; background:rgba(21,34,48,.8); border-radius:12px; padding:.35rem .65rem;
  font-size:.82rem; color:{TEXT}; box-shadow:0 0 18px -8px currentColor; animation:fadeUp .5s ease both; }}
.fca-node i {{ font-style:normal; color:{MUTED}; font-size:.64rem; display:block; letter-spacing:.12em; }}
.fca-rel {{ color:var(--em); font:600 .66rem 'JetBrains Mono', monospace; }}
.fca-gauge {{ font-family:'Space Grotesk'; font-size:3.2rem; font-weight:700; letter-spacing:-.03em; color:var(--em2);
  line-height:1; animation:glow 3s ease-in-out infinite; }}
.fca-foot {{ color:{MUTED}; font-size:.74rem; margin-top:1.6rem; border-top:1px solid var(--line); padding-top:.7rem; }}

/* ---------- widgets ---------- */
.stButton button {{ border-radius:12px; border:1px solid rgba(16,185,129,.35); transition:all .2s; }}
.stButton button:hover {{ border-color:var(--em); box-shadow:0 0 0 3px rgba(16,185,129,.15); transform:translateY(-1px); }}
.stButton button[kind="primary"] {{ background:linear-gradient(135deg,#10B981,#0E8F68); color:#03140D; font-weight:700; border:none;
  box-shadow:0 8px 24px -10px rgba(16,185,129,.8); }}
div[data-testid="stMetric"] {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:.6rem .9rem; }}
.stTabs [data-baseweb="tab-list"] {{ gap:.4rem; background:rgba(10,15,20,.5); padding:.3rem; border-radius:14px; border:1px solid var(--line); }}
.stTabs [data-baseweb="tab"] {{ border-radius:10px; padding:.45rem 1rem; height:auto; }}
.stTabs [aria-selected="true"] {{ background:linear-gradient(135deg, rgba(16,185,129,.25), rgba(16,185,129,.08)); }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display:none; }}
[data-testid="stExpander"] details {{ border:1px solid var(--line); border-radius:14px; background:rgba(12,20,28,.5); }}
[data-testid="stPlotlyChart"] {{ animation:fadeUp .7s ease both; }}
[data-testid="stDataFrame"] {{ border-radius:12px; overflow:hidden; border:1px solid var(--line); }}
code {{ color:#8EF0C9 !important; }}
::-webkit-scrollbar {{ width:9px; height:9px; }} ::-webkit-scrollbar-thumb {{ background:#1E3A30; border-radius:9px; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def _hero_visual(kind: str) -> str:
    rng = np.random.default_rng(len(kind))
    if kind == "graph":
        pts = [(60, 60)] + [(60 + 42 * np.cos(a), 60 + 42 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 9)[:-1]]
        outer = [(60 + 58 * np.cos(a), 60 + 58 * np.sin(a)) for a in np.linspace(0.2, 2 * np.pi + .2, 13)[:-1]]
        lines = "".join(f'<line x1="60" y1="60" x2="{x:.1f}" y2="{y:.1f}" stroke="#10B981" stroke-opacity=".5" '
                        f'stroke-dasharray="4 4" style="animation:dash 2s linear infinite"/>' for x, y in pts[1:])
        lines += "".join(f'<line x1="{pts[1 + i % 8][0]:.1f}" y1="{pts[1 + i % 8][1]:.1f}" x2="{x:.1f}" y2="{y:.1f}" '
                         f'stroke="#338CED" stroke-opacity=".35"/>' for i, (x, y) in enumerate(outer))
        cols = ["#8EF0C9", "#338CED", "#E76624", "#B9A6F5"]
        dots = "".join(f'<circle class="dot" cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{cols[i % 4]}" '
                       f'style="animation-delay:{i * .2:.1f}s"/>' for i, (x, y) in enumerate(pts[1:] + outer))
        return (f'<svg class="radar" viewBox="-4 -4 128 128">{lines}{dots}'
                f'<circle cx="60" cy="60" r="9" fill="#10B981"/><circle cx="60" cy="60" r="15" fill="none" '
                f'stroke="#10B981" stroke-opacity=".4"><animate attributeName="r" values="10;22;10" dur="2.6s" '
                f'repeatCount="indefinite"/><animate attributeName="stroke-opacity" values=".6;0;.6" dur="2.6s" '
                f'repeatCount="indefinite"/></circle></svg>')
    # radar tactique : demi-terrain + balayage + tirs pulsants
    shots = "".join(f'<circle class="dot" cx="{60 + rng.normal(0, 14):.1f}" cy="{30 + abs(rng.normal(0, 16)):.1f}" r="2.5" '
                    f'fill="{"#8EF0C9" if rng.random() < .25 else "#10B981"}" style="animation-delay:{rng.random() * 2.4:.2f}s"/>'
                    for _ in range(26))
    return ('<svg class="radar" viewBox="0 0 120 120"><defs><radialGradient id="rg"><stop offset="0" stop-color="#10B981" '
            'stop-opacity=".35"/><stop offset="1" stop-color="#10B981" stop-opacity="0"/></radialGradient>'
            '<linearGradient id="sw" x1="0" x2="1"><stop offset="0" stop-color="#10B981" stop-opacity="0"/>'
            '<stop offset="1" stop-color="#10B981" stop-opacity=".55"/></linearGradient></defs>'
            '<circle cx="60" cy="60" r="58" fill="url(#rg)" stroke="#10B981" stroke-opacity=".35"/>'
            '<circle cx="60" cy="60" r="40" fill="none" stroke="#10B981" stroke-opacity=".18"/>'
            '<circle cx="60" cy="60" r="20" fill="none" stroke="#10B981" stroke-opacity=".18"/>'
            '<rect x="34" y="6" width="52" height="24" fill="none" stroke="#8EF0C9" stroke-opacity=".45"/>'
            '<rect x="48" y="6" width="24" height="9" fill="none" stroke="#8EF0C9" stroke-opacity=".45"/>'
            '<path d="M48 30 A14 14 0 0 0 72 30" fill="none" stroke="#8EF0C9" stroke-opacity=".45"/>'
            '<line x1="2" y1="60" x2="118" y2="60" stroke="#10B981" stroke-opacity=".15"/>'
            '<line x1="60" y1="2" x2="60" y2="118" stroke="#10B981" stroke-opacity=".15"/>'
            '<g class="sweep"><path d="M60 60 L60 2 A58 58 0 0 1 110 31 Z" fill="url(#sw)" opacity=".6"/></g>'
            f'{shots}</svg>')


def hero(kicker: str, title: str, subtitle: str, chips: list[tuple[str, str]] | None = None, visual: str = "radar"):
    chip_html = "".join(f'<span class="fca-chip {cls}">{esc(t)}</span>' for t, cls in (chips or []))
    st.markdown(f'<div class="fca-hero"><div class="txt"><div class="kicker">{esc(kicker)}</div><h1>{esc(title)}</h1>'
                f'<p>{esc(subtitle)}</p>{chip_html}</div>{_hero_visual(visual)}</div>', unsafe_allow_html=True)


def sparkline(values, color: str = EMERALD) -> str:
    v = np.asarray(list(values), dtype=float)
    if len(v) < 2 or np.ptp(v) == 0:
        return ""
    x = np.linspace(0, 100, len(v))
    y = 24 - (v - v.min()) / np.ptp(v) * 20
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
    area = f"0,26 {pts} 100,26"
    gid = f"g{abs(hash(pts)) % 10**6}"
    return (f'<svg viewBox="0 0 100 26" preserveAspectRatio="none"><defs><linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0" stop-color="{color}" stop-opacity=".35"/><stop offset="1" stop-color="{color}" stop-opacity="0"/>'
            f'</linearGradient></defs><polygon points="{area}" fill="url(#{gid})"/>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.6" vector-effect="non-scaling-stroke"/>'
            f'<circle cx="{x[-1]:.1f}" cy="{y[-1]:.1f}" r="2" fill="{color}"/></svg>')


def kpi(col, label: str, value: str, sub: str = "", spark=None):
    col.markdown(f'<div class="fca-kpi"><div class="lbl">{esc(label)}</div><div class="val">{esc(value)}</div>'
                 f'<div class="sub">{sub}</div>{sparkline(spark) if spark is not None else ""}</div>',
                 unsafe_allow_html=True)


def section(num: str, title: str, sub: str = ""):
    st.markdown(f'<div class="fca-section"><span class="n">{esc(num)}</span><span class="t">{esc(title)}</span>'
                f'<span class="s">{esc(sub)}</span></div>', unsafe_allow_html=True)


def insight(text: str, source: str = ""):
    st.markdown(f'<div class="fca-insight">{text}<small>{esc(source)}</small></div>', unsafe_allow_html=True)


def footer(text: str):
    st.markdown(f'<div class="fca-foot">{text}</div>', unsafe_allow_html=True)


def path_html(path: list[tuple[str, str, str]]) -> str:
    parts = []
    for i, (label, name, rel) in enumerate(path):
        if i:
            parts.append(f'<span class="fca-rel">─[:{esc(rel)}]→</span>')
        color = NODE_COLORS.get(label, TEXT)
        parts.append(f'<span class="fca-node" style="border-color:{color}"><i>{esc(label.upper())}</i>{esc(name)}</span>')
    return f'<div class="fca-path">{"".join(parts)}</div>'


# ---- Terrain ---------------------------------------------------------------- #
def pitch_figure(height: int = 520, full_width: bool = True) -> go.Figure:
    """Demi-terrain vertical (but en haut). x : largeur 0-68 m, y : longueur 52.5-105 m."""
    line = dict(color="rgba(200,240,225,.32)", width=1.6)
    shapes = [dict(type="rect", x0=-1, y0=51.5, x1=69, y1=108, line=dict(width=0), fillcolor="#07120E", layer="below"),
              dict(type="rect", x0=0, y0=52.5, x1=68, y1=105, line=dict(width=0), fillcolor="#0B1D16", layer="below")]
    for i in range(7):                     # bandes de tonte
        y0 = 52.5 + i * 7.5
        if i % 2 == 0:
            shapes.append(dict(type="rect", x0=0, x1=68, y0=y0, y1=min(y0 + 7.5, 105), layer="below",
                               fillcolor="rgba(16,185,129,0.06)", line=dict(width=0)))
    shapes += [
        dict(type="rect", x0=0, y0=52.5, x1=68, y1=105, line=line),
        dict(type="rect", x0=13.84, y0=88.5, x1=54.16, y1=105, line=line, fillcolor="rgba(16,185,129,.035)"),
        dict(type="rect", x0=24.84, y0=99.5, x1=43.16, y1=105, line=line, fillcolor="rgba(16,185,129,.05)"),
        dict(type="circle", x0=33.8, y0=93.8, x1=34.2, y1=94.2, line=line, fillcolor="rgba(200,240,225,.5)"),
        dict(type="path", path=_arc(34, 94, 9.15, 216.9, 323.1), line=line),
        dict(type="path", path=_arc(34, 52.5, 9.15, 0, 180), line=line),
        dict(type="rect", x0=30.34, y0=105, x1=37.66, y1=107.2, line=dict(color="#E6EDF3", width=2.2),
             fillcolor="rgba(230,237,243,.06)"),
    ]
    for gx in np.arange(31.2, 37.66, 0.9):    # filet
        shapes.append(dict(type="line", x0=gx, x1=gx, y0=105, y1=107.2, line=dict(color="rgba(230,237,243,.18)", width=1)))
    shapes.append(dict(type="line", x0=30.34, x1=37.66, y0=106.1, y1=106.1, line=dict(color="rgba(230,237,243,.18)", width=1)))
    fig = go.Figure()
    fig.update_layout(shapes=shapes, height=height,
                      xaxis=dict(range=[-1, 69], visible=False, fixedrange=True),
                      yaxis=dict(range=[51.5, 108], visible=False, fixedrange=True, scaleanchor="x", scaleratio=1),
                      margin=dict(l=0, r=0, t=10, b=0), showlegend=True, dragmode=False)
    return fig


def add_angle_cone(fig: go.Figure, px: float, py: float, color: str = EMERALD, name: str = "Angle de tir"):
    """Triangle tireur -> poteaux : visualise l'angle de but visible."""
    fig.add_trace(go.Scatter(x=[px, 30.34, 37.66, px], y=[py, 105, 105, py], fill="toself", mode="lines",
                             fillcolor="rgba(16,185,129,.16)" if color == EMERALD else "rgba(230,237,243,.07)",
                             line=dict(color=color, width=1.2, dash="dot"), hoverinfo="skip", name=name,
                             showlegend=False))
    return fig


def _arc(cx, cy, r, a0, a1, n=40):
    t = np.radians(np.linspace(a0, a1, n))
    pts = [f"{cx + r * np.cos(a):.2f},{cy + r * np.sin(a):.2f}" for a in t]
    return "M " + " L ".join(pts)


def add_shots(fig: go.Figure, df: pd.DataFrame, highlight: int | None = None, size_scale: float = 26):
    for grp in ["Non cadré / contré", "Arrêté", "But"]:      # buts dessinés au-dessus
        color = RESULT_COLORS[grp]
        d = df[df.result_group == grp]
        if d.empty:
            continue
        fig.add_trace(go.Scatter(
            x=d.pitch_x, y=d.pitch_y, mode="markers", name=f"{grp} ({len(d)})",
            customdata=np.stack([d.shot_id, d.player, d.xG, d.minute, d.situation, d.shotType,
                                 d.opponent, d.distance], axis=1),
            marker=dict(size=(10 if grp == "But" else 6) + d.xG * size_scale, color=color,
                        symbol=RESULT_SYMBOLS[grp], opacity={"But": 0.95, "Arrêté": 0.6, "Non cadré / contré": 0.4}[grp],
                        line=dict(width=1.5 if grp != "Non cadré / contré" else 1.6,
                                  color=SURFACE if grp != "Non cadré / contré" else color)),
            hovertemplate="<b>%{customdata[1]}</b> · %{customdata[3]}'<br>xG <b>%{customdata[2]:.2f}</b>"
                          " · %{customdata[7]:.1f} m<br>%{customdata[4]} · %{customdata[5]}"
                          "<br>vs %{customdata[6]}<extra>Tir #%{customdata[0]}</extra>"))
    if highlight is not None and (df.shot_id == highlight).any():
        r = df[df.shot_id == highlight].iloc[0]
        fig.add_trace(go.Scatter(x=[r.pitch_x], y=[r.pitch_y], mode="markers", name="Tir sélectionné",
                                 hoverinfo="skip",
                                 marker=dict(size=34, color="rgba(0,0,0,0)", line=dict(color=TEXT, width=2.5))))
    return fig


# ---- Filtres globaux ------------------------------------------------------- #
def global_filters(shots: pd.DataFrame, source: str):
    """Panneau latéral partagé : toutes les pages lisent st.session_state."""
    ss = st.session_state
    ss.setdefault("f_team", "Toutes les équipes")
    ss.setdefault("f_player", "Tous les joueurs")
    ss.setdefault("f_situations", sorted(shots.situation.unique()))
    ss.setdefault("f_minutes", (0, 95))
    ss.setdefault("selected_shot", None)

    with st.sidebar:
        st.markdown('<div class="fca-live"><i></i>LIVE · PREMIER LEAGUE 24/25</div>', unsafe_allow_html=True)
        st.caption("FILTRES GLOBAUX · appliqués à toutes les pages")
        teams = ["Toutes les équipes"] + sorted(shots.team.unique())
        st.selectbox("Équipe", teams, key="f_team")
        pool = shots if ss.f_team == "Toutes les équipes" else shots[shots.team == ss.f_team]
        players = ["Tous les joueurs"] + sorted(pool.player.unique())
        if ss.f_player not in players:
            ss.f_player = "Tous les joueurs"
        st.selectbox("Joueur", players, key="f_player")
        st.multiselect("Situations de jeu", sorted(shots.situation.unique()), key="f_situations")
        st.slider("Minutes", 0, 95, key="f_minutes")
        if st.button("Réinitialiser les filtres", width="stretch"):
            for k in ("f_team", "f_player", "f_situations", "f_minutes", "selected_shot"):
                ss.pop(k, None)
            st.rerun()
        if source == "sample":
            st.markdown('<span class="fca-chip warn">● DONNÉES D\'EXEMPLE SYNTHÉTIQUES</span>', unsafe_allow_html=True)
            st.caption("Déposez `data/football_shots.csv` (Membre 1) pour basculer sur les vraies données Understat.")
        else:
            st.markdown('<span class="fca-chip on">● DONNÉES RÉELLES · football_shots.csv</span>', unsafe_allow_html=True)
        if ss.selected_shot is not None:
            st.markdown(f'<span class="fca-chip on">Tir actif #{ss.selected_shot}</span>', unsafe_allow_html=True)


def apply_filters(shots: pd.DataFrame, use_player: bool = True) -> pd.DataFrame:
    ss = st.session_state
    df = shots
    if ss.get("f_team", "Toutes les équipes") != "Toutes les équipes":
        df = df[df.team == ss.f_team]
    if use_player and ss.get("f_player", "Tous les joueurs") != "Tous les joueurs":
        df = df[df.player == ss.f_player]
    if ss.get("f_situations"):
        df = df[df.situation.isin(ss.f_situations)]
    lo, hi = ss.get("f_minutes", (0, 95))
    return df[(df.minute >= lo) & (df.minute <= hi)]


def scope_label() -> str:
    ss = st.session_state
    parts = [ss.get("f_team", "Toutes les équipes")]
    if ss.get("f_player", "Tous les joueurs") != "Tous les joueurs":
        parts.append(ss.f_player)
    return " · ".join(parts)


def add_shots_xg(fig: go.Figure, df: pd.DataFrame):
    """Vue « xG » : couleur et taille = xG (rampe émeraude), buts cerclés de blanc."""
    d = df.sort_values("xG")
    fig.add_trace(go.Scatter(
        x=d.pitch_x, y=d.pitch_y, mode="markers", name="Tir (couleur = xG)",
        customdata=np.stack([d.shot_id, d.player, d.xG, d.minute, d.situation, d.result], axis=1),
        marker=dict(size=5 + d.xG * 26, color=d.xG, colorscale=XG_SCALE, cmin=0, cmax=0.6, opacity=0.85,
                    line=dict(width=np.where(d.is_goal == 1, 1.6, 0), color=TEXT),
                    colorbar=dict(title="xG", thickness=10, len=0.5, x=1.0, y=0.75)),
        hovertemplate="<b>%{customdata[1]}</b> · %{customdata[3]}'<br>xG <b>%{customdata[2]:.2f}</b>"
                      "<br>%{customdata[4]} · %{customdata[5]}<extra>Tir #%{customdata[0]}</extra>"))
    fig.update_layout(showlegend=False)
    return fig


def facts(items: list[tuple[str, str]], cols: int = 3):
    """Grille compacte libellé / valeur (évite la troncature de st.metric)."""
    cells = "".join(f'<div style="background:{SURFACE};border:1px solid {GRID};border-radius:10px;padding:.5rem .7rem">'
                    f'<div style="color:{MUTED};font-size:.68rem;letter-spacing:.1em;text-transform:uppercase">{esc(k)}</div>'
                    f'<div style="color:{TEXT};font-weight:700;font-size:1.02rem">{esc(v)}</div></div>'
                    for k, v in items)
    st.markdown(f'<div style="display:grid;grid-template-columns:repeat({cols},1fr);gap:.5rem;margin:.6rem 0">'
                f'{cells}</div>', unsafe_allow_html=True)
