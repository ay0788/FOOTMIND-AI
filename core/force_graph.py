"""Graphe de connaissances interactif (SVG + JavaScript, sans dépendance externe).

Fonctionnalités : simulation de forces, nœuds déplaçables à la souris, survol qui
met en lumière le voisinage, info-bulle, flux animé sur les relations, zoom molette.
"""
from __future__ import annotations

import json

import networkx as nx
import streamlit.components.v1 as components

from core.ui import NODE_COLORS

TEMPLATE = r"""
<div id="wrap" style="position:relative;width:100%;height:__H__px;border-radius:18px;overflow:hidden;
  background:radial-gradient(600px 400px at 50% 45%, rgba(16,185,129,.10), transparent 70%), #0A0F14;
  border:1px solid rgba(142,240,201,.10);font-family:Inter,system-ui,sans-serif">
<svg id="svg" width="100%" height="100%"></svg>
<div id="tip" style="position:absolute;pointer-events:none;opacity:0;transition:opacity .15s;background:rgba(15,22,32,.95);
  border:1px solid #10B981;border-radius:10px;padding:.45rem .65rem;color:#E6EDF3;font-size:12px;max-width:260px;
  box-shadow:0 10px 30px -10px rgba(16,185,129,.6)"></div>
<div id="legend" style="position:absolute;left:12px;bottom:10px;display:flex;gap:10px;flex-wrap:wrap;font-size:11px;color:#8B9BAB"></div>
<div style="position:absolute;right:12px;top:10px;font:600 10px 'JetBrains Mono',monospace;color:#10B981;letter-spacing:.15em">
  ● LIVE GRAPH · glisser · survoler · molette</div>
</div>
<script>
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const DATA = __DATA__;
const COLORS = __COLORS__;
const svg = document.getElementById('svg'), tip = document.getElementById('tip'), wrap = document.getElementById('wrap');
const NS = 'http://www.w3.org/2000/svg';
let W = wrap.clientWidth, H = wrap.clientHeight;
const el = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); (p||svg).appendChild(e); return e; };

const defs = el('defs', {});
defs.innerHTML = `<filter id="glow" x="-80%" y="-80%" width="260%" height="260%"><feGaussianBlur stdDeviation="4" result="b"/>
<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
<style>.flow{stroke-dasharray:3 7;animation:fl 1.2s linear infinite}@keyframes fl{to{stroke-dashoffset:-20}}
@keyframes popin{from{transform:scale(0);opacity:0}to{transform:scale(1);opacity:1}}
.nd{transform-box:fill-box;transform-origin:center;animation:popin .7s cubic-bezier(.2,1.4,.4,1) both}
@keyframes halo{0%,100%{r:var(--r0);opacity:.35}50%{r:var(--r1);opacity:.05}}</style>`;
const view = el('g', {});
const gl = el('g', {}, view), gn = el('g', {}, view);

const nodes = DATA.nodes.map((n, i) => ({...n, x: W/2 + Math.cos(i) * 40 * Math.sqrt(i+1), y: H/2 + Math.sin(i) * 40 * Math.sqrt(i+1), vx:0, vy:0}));
const idx = Object.fromEntries(nodes.map((n, i) => [n.id, i]));
const links = DATA.links.map(l => ({...l, s: nodes[idx[l.source]], t: nodes[idx[l.target]]}));
const nb = {}; nodes.forEach(n => nb[n.id] = new Set([n.id]));
links.forEach(l => { nb[l.source].add(l.target); nb[l.target].add(l.source); });
const center = nodes.find(n => n.center); if (center) { center.x = W/2; center.y = H/2; }

links.forEach(l => {
  l.base = el('line', {stroke: '#24384A', 'stroke-width': 1.1}, gl);
  l.fx = el('line', {stroke: COLORS[l.s.label] || '#10B981', 'stroke-width': 1.4, class: (l.s.center||l.t.center) ? 'flow' : '', opacity: (l.s.center||l.t.center) ? .8 : 0}, gl);
});
nodes.forEach((n, i) => {
  n.g = el('g', {style: 'cursor:grab'}, gn);
  const inner = el('g', {class: 'nd', style: `animation-delay:${Math.min(i*12, 700)}ms`}, n.g);
  const c = COLORS[n.label] || '#10B981';
  if (n.center) el('circle', {r: n.r + 10, fill: c, style: `--r0:${n.r+6}px;--r1:${n.r+22}px;animation:halo 2.4s ease-in-out infinite`}, inner);
  n.c = el('circle', {r: n.r, fill: c, stroke: '#0A0F14', 'stroke-width': 2, filter: (n.center || n.label !== 'Shot') ? 'url(#glow)' : ''}, inner);
  if (n.label === 'Team') n.c.setAttribute('fill-opacity', .9);
  if (n.text) {
    n.t = el('text', {y: -n.r - 6, 'text-anchor': 'middle', fill: n.center ? '#FFFFFF' : '#C9D6E2',
      'font-size': n.center ? 14 : 10.5, 'font-weight': n.center ? 700 : 500, 'paint-order': 'stroke', stroke: '#0A0F14', 'stroke-width': 3}, inner);
    n.t.textContent = n.text;
  }
  n.g.addEventListener('mouseenter', e => focus(n, true));
  n.g.addEventListener('mouseleave', e => focus(n, false));
  n.g.addEventListener('mousedown', e => { drag = n; n.fixed = true; e.preventDefault(); alpha = Math.max(alpha, .3); });
});
const lg = document.getElementById('legend');
[...new Set(nodes.map(n => n.label))].forEach(l => lg.insertAdjacentHTML('beforeend',
  `<span><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${COLORS[l]};box-shadow:0 0 8px ${COLORS[l]};margin-right:4px"></i>${l}</span>`));

function focus(n, on) {
  const s = nb[n.id];
  nodes.forEach(m => m.g.style.opacity = on ? (s.has(m.id) ? 1 : .12) : 1);
  links.forEach(l => { const hit = l.source === n.id || l.target === n.id;
    l.base.setAttribute('stroke', on && hit ? '#10B981' : '#24384A'); l.base.setAttribute('stroke-width', on && hit ? 2 : 1.1);
    l.base.style.opacity = on ? (hit ? 1 : .1) : 1; l.fx.style.opacity = on ? (hit ? 1 : 0) : ''; if (on && hit) l.fx.setAttribute('class', 'flow'); });
  if (on) {
    const rels = links.filter(l => l.source === n.id || l.target === n.id);
    const counts = {}; rels.forEach(l => counts[l.type] = (counts[l.type]||0) + 1);
    tip.innerHTML = `<div style="color:${COLORS[n.label]};font:600 10px JetBrains Mono;letter-spacing:.12em">${n.label.toUpperCase()}</div>
      <b>${esc(n.name)}</b>${n.info ? '<br>' + n.info : ''}<div style="margin-top:4px;color:#8B9BAB">` +
      Object.entries(counts).map(([k, v]) => `<span style="font-family:JetBrains Mono;color:#10B981">:${k}</span> ×${v}`).join('<br>') + '</div>';
    tip.style.opacity = 1;
  } else tip.style.opacity = 0;
}
let drag = null, scale = 1, tx = 0, ty = 0;
wrap.addEventListener('mousemove', e => {
  const r = wrap.getBoundingClientRect();
  tip.style.left = Math.min(e.clientX - r.left + 14, W - 270) + 'px'; tip.style.top = (e.clientY - r.top + 14) + 'px';
  if (drag) { drag.x = (e.clientX - r.left - tx) / scale; drag.y = (e.clientY - r.top - ty) / scale; drag.vx = drag.vy = 0; alpha = Math.max(alpha, .25); }
});
window.addEventListener('mouseup', () => { if (drag && !drag.center) drag.fixed = false; drag = null; });
wrap.addEventListener('wheel', e => { e.preventDefault(); const k = e.deltaY < 0 ? 1.1 : 0.9;
  const r = wrap.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  tx = mx - (mx - tx) * k; ty = my - (my - ty) * k; scale *= k; view.setAttribute('transform', `translate(${tx},${ty}) scale(${scale})`); }, {passive: false});

let alpha = 1;
function tick() {
  if (alpha > 0.005) {
    for (let i = 0; i < nodes.length; i++) for (let j = i + 1; j < nodes.length; j++) {
      const a = nodes[i], b = nodes[j]; let dx = b.x - a.x, dy = b.y - a.y, d2 = dx*dx + dy*dy + .01;
      const f = 2600 * alpha / d2, d = Math.sqrt(d2); dx /= d; dy /= d;
      a.vx -= dx * f * (b.r/8); a.vy -= dy * f * (b.r/8); b.vx += dx * f * (a.r/8); b.vy += dy * f * (a.r/8);
    }
    links.forEach(l => { const dx = l.t.x - l.s.x, dy = l.t.y - l.s.y, d = Math.sqrt(dx*dx + dy*dy) || 1;
      const k = (d - l.len) * 0.03 * alpha, fx = dx / d * k, fy = dy / d * k;
      l.s.vx += fx; l.s.vy += fy; l.t.vx -= fx; l.t.vy -= fy; });
    nodes.forEach(n => { n.vx += (W/2 - n.x) * 0.002 * alpha; n.vy += (H/2 - n.y) * 0.003 * alpha;
      if (n.center && !drag) { n.x = W/2; n.y = H/2; n.vx = n.vy = 0; }
      if (!n.fixed) { n.vx *= 0.82; n.vy *= 0.82; n.x += n.vx; n.y += n.vy; }
      n.x = Math.max(20, Math.min(W - 20, n.x)); n.y = Math.max(24, Math.min(H - 30, n.y)); });
    alpha *= 0.992;
  }
  links.forEach(l => { for (const ln of [l.base, l.fx]) { ln.setAttribute('x1', l.s.x); ln.setAttribute('y1', l.s.y); ln.setAttribute('x2', l.t.x); ln.setAttribute('y2', l.t.y); } });
  nodes.forEach(n => n.g.setAttribute('transform', `translate(${n.x},${n.y})`));
  requestAnimationFrame(tick);
}
tick();
</script>
"""

SIZES = {"Team": 17, "Player": 11, "Match": 8, "Zone": 10, "Situation": 9}


def render(sub: nx.MultiDiGraph, center: str, height: int = 600):
    nodes, links = [], []
    for n, d in sub.nodes(data=True):
        lab = d.get("label")
        is_c = n == center
        if lab == "Shot":
            r = 4 + 16 * d.get("xG", 0)
            info = f"xG {d.get('xG', 0):.2f} · {d.get('result')}<br>{d.get('minute')}' · {d.get('shotType')} · {d.get('distance')} m"
            text = f"xG {d.get('xG', 0):.2f}" if is_c else ""
        else:
            r = SIZES.get(lab, 9)
            info = ""
            text = d.get("name", "") if (lab != "Match" or is_c) else ""
        nodes.append({"id": n, "label": lab, "name": d.get("name", n), "r": 24 if is_c else r,
                      "center": is_c, "info": info, "text": text})
    nodes.sort(key=lambda n: n["center"])        # centre dessiné en dernier (au-dessus)
    for u, v, d in sub.edges(data=True):
        ln = 120 if center in (u, v) else 75
        if d["type"] == "PLAYS_FOR":
            ln = 160
        links.append({"source": u, "target": v, "type": d["type"], "len": ln})
    html = (TEMPLATE.replace("__DATA__", json.dumps({"nodes": nodes, "links": links}).replace("</", "<\\/"))
            .replace("__COLORS__", json.dumps(NODE_COLORS)).replace("__H__", str(height)))
    components.html(html, height=height + 4)
