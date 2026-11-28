"""Draw the extracted recipe as a small interactive graph (pyvis, self-contained HTML).

Colours follow the project's KG viewer: Recipe orange, Ingredient green, Step blue-grey
(numbered boxes joined by "next" edges), Process red, Utensil purple.
"""
from __future__ import annotations

import re

import pandas as pd

from .extractor import ExtractionResult

COL = {"Recipe": "#E87A1E", "Ingredient": "#2E8B57", "Step": "#8FA3BF", "Process": "#C0392B", "Utensil": "#7D3C98"}


def build_graph(result: ExtractionResult, title: str) -> tuple[list[dict], list[dict]]:
    """Return (nodes, edges) as plain dicts."""
    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    rid = "recipe"
    nodes[rid] = {"id": rid, "label": (title or "recipe")[:40], "color": COL["Recipe"], "size": 34,
                  "title": f"Recipe: {title or 'untitled'}"}
    line_states: dict[tuple[str, int], list[str]] = {}
    for e in result.entities:
        if e.label == "STATE":
            line_states.setdefault((e.source, e.sentence), []).append(e.text)
    for e in result.entities:
        if e.label == "INGREDIENT" and e.normalized:
            nid = "ing:" + e.normalized
            tip = e.normalized
            states = line_states.get(("ingredients", e.sentence))
            if states:
                tip += "\nstate: " + ", ".join(states)
            if nid not in nodes:
                nodes[nid] = {"id": nid, "label": e.normalized, "color": COL["Ingredient"], "title": tip}
                edges.append({"from": rid, "to": nid, "label": "contains"})
    n_steps = len(result.step_lines)
    for j in range(n_steps):
        sid = f"step:{j}"
        tip = result.step_lines[j]
        states = line_states.get(("steps", j))
        if states:
            tip += "\nstate: " + ", ".join(states)
        nodes[sid] = {"id": sid, "label": str(j + 1), "color": COL["Step"], "shape": "box", "title": tip}
        edges.append({"from": rid, "to": sid, "color": "#CCCCCC"})
        if j:
            edges.append({"from": f"step:{j - 1}", "to": sid, "label": "next", "color": "#8FA3BF"})
    seen: set[tuple[str, str]] = set()
    for e in result.entities:
        if e.source != "steps" or e.label not in ("PROCESS", "UTENSIL"):
            continue
        name = e.normalized or e.text.lower()
        kind = "proc" if e.label == "PROCESS" else "utensil"
        nid, sid = f"{kind}:{name}", f"step:{e.sentence}"
        if nid not in nodes:
            nodes[nid] = {"id": nid, "label": name, "size": 14,
                          "color": COL["Process" if kind == "proc" else "Utensil"]}
        if (sid, nid) not in seen:
            seen.add((sid, nid))
            edges.append({"from": sid, "to": nid, "label": "process" if kind == "proc" else "utensil"})
    return list(nodes.values()), edges


def edge_table(nodes: list[dict], edges: list[dict]) -> pd.DataFrame:
    label = {n["id"]: n["label"] for n in nodes}
    return pd.DataFrame([{"from": label.get(e["from"], e["from"]), "relation": e.get("label", ""),
                          "to": label.get(e["to"], e["to"])} for e in edges])


def to_pyvis_html(nodes: list[dict], edges: list[dict], height: str = "600px") -> str:
    """Self-contained HTML (scripts inlined, no CDN requests)."""
    from pyvis.network import Network
    net = Network(height=height, width="100%", bgcolor="#FFFFFF", font_color="#14243F", directed=True,
                  cdn_resources="in_line")
    net.barnes_hut(gravity=-6000, spring_length=140)
    for n in nodes:
        n = dict(n)
        nid = n.pop("id")
        net.add_node(nid, **n)
    for e in edges:
        e = dict(e)
        net.add_edge(e.pop("from"), e.pop("to"), **e)
    html = net.generate_html()
    # pyvis always links Bootstrap from a CDN; drop it so the page needs no network (only styling is lost).
    html = re.sub(r"<link\s+href=\"https://[^>]*>", "", html)
    html = re.sub(r"<script\s+src=\"https://[^>]*>\s*</script>", "", html)
    html = re.sub(r"<!--\s*<link[^>]*node_modules.*?-->", "", html, flags=re.S)  # commented-out dev tags
    return html
