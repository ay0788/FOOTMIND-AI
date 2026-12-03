"""Bounded NetworkX/PyVis rendering with inline assets and escaped tooltips."""

import json
from html import escape

import networkx as nx
from pyvis.network import Network

COLORS = {
    "Player": "#2563eb",
    "Team": "#16a34a",
    "Shot": "#f97316",
    "Match": "#64748b",
    "Situation": "#9333ea",
    "Zone": "#8b5cf6",
}


def to_networkx(network: dict) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for node in network["nodes"]:
        graph.add_node(node["id"], **node)
    for edge in network["edges"]:
        graph.add_edge(edge["source"], edge["target"], key=edge["id"], **edge)
    return graph


def network_html(network: dict) -> str:
    """Render service network data. All JavaScript/CSS are embedded for offline use."""
    if len(network["nodes"]) > 500 or len(network["edges"]) > 1000:
        raise ValueError("Network too large; request a smaller focused network")
    graph = to_networkx(network)
    visual = Network(height="620px", directed=True, cdn_resources="in_line")
    for key, node in graph.nodes(data=True):
        visual.add_node(
            key,
            label=escape(str(node["label"])),
            color=COLORS[node["type"]],
            title=escape(json.dumps(node["properties"], ensure_ascii=False, indent=2)),
        )
    for a, b, edge in graph.edges(data=True):
        visual.add_edge(a, b, title=edge["type"], label=edge["type"], arrows="to")
    visual.set_options(
        '{"physics":{"stabilization":{"iterations":100}},"edges":{"font":{"size":9}}}'
    )
    return visual.generate_html()
