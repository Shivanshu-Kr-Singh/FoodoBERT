"""Draw part of the knowledge graph as an interactive HTML page (open it in a browser).

Run:
  python scripts/view_kg.py --kg knowledge_graph/triples/sample_kg.nt --title chicken   # bundled 300-recipe sample
  python scripts/view_kg.py                      # a random recipe from kg.nt
  python scripts/view_kg.py --title "pancake"    # first recipe whose title contains the text
  python scripts/view_kg.py --ingredient onion   # ingredients that co-occur with onion (top 25)
  python scripts/view_kg.py --ontology           # the class hierarchy (ontology.ttl)
Output: reports/kg_view.html (self-contained). Uses a small kg.nt (3K recipes) or the bundled sample_kg.nt only, so memory stays small.
"""
import argparse
import json
import random
import re
import webbrowser
from collections import Counter, defaultdict
from pathlib import Path

from pyvis.network import Network

ROOT = Path(__file__).resolve().parents[1]
FO = "http://foodobert.org/ontology#"
LINE = re.compile(r'^<([^>]*)> <([^>]*)> (<[^>]*>|".*"(?:\^\^<[^>]*>)?) \.$')
COL = {"Recipe": "#E87A1E", "Spec": "#BBBBBB", "Ingredient": "#2E8B57", "Step": "#8FA3BF", "Process": "#C0392B",
       "Utensil": "#7D3C98", "Cuisine": "#F4D03F", "Diet": "#1ABC9C", "State": "#D35400", "Category": "#34495E"}


def short(u: str) -> str:
    return u.split("#")[-1].strip("<>")


def load(path: Path):
    if not path.is_file():
        sample = ROOT / "knowledge_graph/triples/sample_kg.nt"
        raise SystemExit(
            f"KG file not found: {path}\n"
            "The full kg.nt is not stored in the repo. Use the bundled 300-recipe sample instead:\n"
            f"  python scripts/view_kg.py --kg {sample.relative_to(ROOT)} --title chicken\n"
            "or rebuild the sample with: python scripts/make_sample_kg.py")
    out = defaultdict(lambda: defaultdict(list))
    for line in open(path, encoding="utf-8"):
        m = LINE.match(line)
        if m:
            s, p, o = m.groups()
            out[s][p.split("#")[-1].rsplit("/", 1)[-1]].append(o.strip("<>") if o.startswith("<") else o.split('"')[1])
    return out


def recipe_graph(g, rid: str, net: Network) -> None:
    r = FO + rid
    title = (g[r].get("title") or g[r].get("label") or [rid])[0]
    net.add_node(r, label=title[:40], color=COL["Recipe"], size=34, title=f"Recipe: {title}")
    for cu in g[r].get("belongsToCuisine", []):
        net.add_node(cu, label=short(cu).replace("cuisine_", ""), color=COL["Cuisine"], shape="box")
        net.add_edge(r, cu, label="cuisine")
    for d in g[r].get("hasDietaryAttribute", []):
        net.add_node(d, label=short(d), color=COL["Diet"], shape="box")
        net.add_edge(r, d, label="diet")
    for sp in g[r].get("hasIngredient", []):
        ing = (g[sp].get("refersToIngredient") or [None])[0]
        if not ing:
            continue
        cat = next((t for t in g[ing].get("type", []) if short(t) not in ("Ingredient", "GlutenSource", "GlutenFreeIngredient", "NonVegetarianIngredient")), None)
        name = (g[ing].get("canonicalName") or [short(ing)])[0]
        q = g[sp].get("hasQuantity", [""])[0]
        u = short((g[sp].get("hasUnit") or [""])[0]).replace("unit_", "")
        st = [short(x).replace("state_", "") for x in g[sp].get("hasState", [])]
        net.add_node(ing, label=name, color=COL["Ingredient"], title=f"{name}\ncategory: {short(cat) if cat else '?'}")
        net.add_edge(r, ing, label=f"{q} {u} {' '.join(st)}".strip() or "contains")
        if cat:
            net.add_node(cat, label=short(cat), color=COL["Category"], shape="box", size=12)
            net.add_edge(ing, cat, label="type", dashes=True)
    steps = sorted(g[r].get("hasStep", []), key=lambda s: int((g[s].get("stepIndex") or ["0"])[0]))
    prev = None
    for s in steps:
        idx = (g[s].get("stepIndex") or ["?"])[0]
        net.add_node(s, label=f"step {int(idx) + 1}" if idx != "?" else "step", color=COL["Step"], shape="box",
                     title=(g[s].get("label") or [""])[0])
        net.add_edge(r, s, color="#CCCCCC")
        if prev:
            net.add_edge(prev, s, label="next", color="#8FA3BF")
        prev = s
        for p in g[s].get("usesProcess", []):
            net.add_node(p, label=short(p).replace("proc_", ""), color=COL["Process"], size=14)
            net.add_edge(s, p, label="process")
        for u in g[s].get("usesUtensil", []):
            net.add_node(u, label=short(u).replace("utensil_", ""), color=COL["Utensil"], size=14)
            net.add_edge(s, u, label="utensil")


def ingredient_graph(g, name: str, net: Network, top: int = 25) -> None:
    recipes = defaultdict(set)
    nm = {}
    for s, props in g.items():
        for ing in props.get("containsIngredient", []):
            recipes[s].add(ing)
        if "canonicalName" in props:
            nm[s] = props["canonicalName"][0]
    centers = [i for i, n in nm.items() if n == name]
    if not centers:
        raise SystemExit(f"ingredient '{name}' not found")
    c = centers[0]
    co = Counter(i for r, ings in recipes.items() if c in ings for i in ings if i != c)
    net.add_node(c, label=name, color=COL["Recipe"], size=36)
    for i, k in co.most_common(top):
        net.add_node(i, label=nm.get(i, short(i)), color=COL["Ingredient"], size=10 + min(25, k / 4))
        net.add_edge(c, i, value=k, title=f"together in {k} recipes")


def ontology_graph(net: Network) -> None:
    from rdflib import RDFS, Graph, URIRef
    from rdflib.namespace import OWL, RDF
    o = Graph().parse(ROOT / "ontology/ontology.ttl", format="turtle")
    classes = {c for c in o.subjects(RDF.type, OWL.Class) if isinstance(c, URIRef)}
    for c in classes:
        net.add_node(str(c), label=short(str(c)), color=COL["Category"], shape="box")
    for c in classes:
        for p in o.objects(c, RDFS.subClassOf):
            if isinstance(p, URIRef) and str(p) in {str(x) for x in classes}:
                net.add_edge(str(c), str(p), arrows="to")


CAT_COL = {"Meat": "#C0392B", "Seafood": "#2980B9", "Dairy": "#F4D03F", "Egg": "#F5B041", "Honey": "#D4AC0D",
           "AnimalDerivedOther": "#922B21", "SpiceHerb": "#8E44AD", "OilFat": "#A04000", "Sweetener": "#EC7063",
           "Legume": "#7D6608", "NutSeed": "#6E2C00", "Grain": "#D2B48C", "Fruit": "#E91E63", "Vegetable": "#2E8B57",
           "Beverage": "#17A589", "Condiment": "#5D6D7E", "BakingIngredient": "#BA4A00", "OtherFood": "#AAB7B8"}


def overview_data(g):
    """Return recipes {rid: set(ingredient iri)}, names, categories, ingredient frequency."""
    recipes, names, cats = {}, {}, {}
    for s, props in g.items():
        if s.startswith(FO + "recipe_") and props.get("containsIngredient"):
            recipes[s] = set(props["containsIngredient"])
        if "canonicalName" in props:
            names[s] = props["canonicalName"][0]
            for t in props.get("type", []):
                if short(t) in CAT_COL:
                    cats[s] = short(t)
    freq = Counter(i for ings in recipes.values() for i in ings)
    return recipes, names, cats, freq


def overview_interactive(g, net: Network, top: int = 150, per_node: int = 5) -> None:
    """Map of the most common ingredients: size = number of recipes, colour = food category, edge = often together."""
    recipes, names, cats, freq = overview_data(g)
    keep = [i for i, _ in freq.most_common(top)]
    ks = set(keep)
    co = Counter()
    for ings in recipes.values():
        sel = sorted(ings & ks)
        for a in range(len(sel)):
            for b in range(a + 1, len(sel)):
                co[(sel[a], sel[b])] += 1
    best = defaultdict(list)
    for (a, b), k in co.items():
        best[a].append((k, b))
        best[b].append((k, a))
    edges = set()
    for a, lst in best.items():
        for k, b in sorted(lst, reverse=True)[:per_node]:
            edges.add((min(a, b), max(a, b), co[(min(a, b), max(a, b))]))
    for i in keep:
        c = cats.get(i, "OtherFood")
        net.add_node(i, label=names.get(i, short(i)), color=CAT_COL.get(c, "#AAB7B8"),
                     size=8 + 30 * (freq[i] / freq[keep[0]]) ** 0.5, title=f"{names.get(i)}\n{c}\nin {freq[i]} recipes")
    for a, b, k in edges:
        net.add_edge(a, b, value=k, color="#CCCCCC", title=f"together in {k} recipes")
    print(f"interactive overview: {len(keep)} ingredients, {len(edges)} links, covering {len(recipes)} recipes")


def overview_static(g, out: Path, min_recipes: int = 3) -> None:
    """Every recipe (orange dots) joined to its ingredients (coloured by category); one big image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    from matplotlib.lines import Line2D
    recipes, names, cats, freq = overview_data(g)
    ings = {i for i, k in freq.items() if k >= min_recipes}
    G = nx.Graph()
    for r, items in recipes.items():
        for i in items & ings:
            G.add_edge(r, i)
    pos = nx.spring_layout(G, k=0.08, iterations=60, seed=1)
    fig, ax = plt.subplots(figsize=(24, 24), dpi=110)
    ax.set_axis_off()
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.15, alpha=0.18, edge_color="#7F8C8D")
    rn = [n for n in G if n in recipes]
    nx.draw_networkx_nodes(G, pos, nodelist=rn, node_size=6, node_color="#E87A1E", alpha=0.7, linewidths=0, ax=ax)
    inn = [n for n in G if n not in recipes]
    nx.draw_networkx_nodes(G, pos, nodelist=inn, node_size=[10 + 6 * freq[i] ** 0.8 for i in inn],
                           node_color=[CAT_COL.get(cats.get(i, "OtherFood"), "#AAB7B8") for i in inn], alpha=0.9,
                           linewidths=0.3, edgecolors="white", ax=ax)
    for i in sorted(inn, key=lambda x: -freq[x])[:40]:
        ax.text(pos[i][0], pos[i][1], names.get(i, ""), fontsize=11, ha="center", va="center", fontweight="bold",
                color="#14243F")
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor="#E87A1E", markersize=10, label="recipe")]
    handles += [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=10, label=k)
                for k, c in CAT_COL.items() if k in set(cats.values())]
    ax.legend(handles=handles, loc="lower left", fontsize=14, frameon=True, title="what the dots are", title_fontsize=15)
    ax.set_title(f"The 3,000-recipe knowledge graph: {len(rn)} recipes, {len(inn)} ingredients used in at least "
                 f"{min_recipes} recipes, {G.number_of_edges()} links", fontsize=22, color="#14243F")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("wrote", out)


def style_large(net: Network, font: int, scale: float, seed: int, static: bool = False) -> None:
    """Big labels, bigger nodes, fixed layout seed and a layout that settles, for high-resolution export."""
    for n in net.nodes:
        n["size"] = n.get("size", 25) * scale * font / 14
        n["font"] = {"size": font, "color": "#14243F", "face": "Helvetica"}
        n["margin"] = font // 2
    for e in net.edges:
        e["font"] = {"size": int(font * 0.9), "color": "#14243F", "strokeWidth": 8, "strokeColor": "#FFFFFF",
                     "background": "#FFFFFF"}
        e["width"] = 3
        e["length"] = 520 if e.get("label") in ("next", "process", "utensil") else 560
        e["arrows"] = {"to": {"enabled": True, "scaleFactor": 1.2}}
    net.set_options(json.dumps({
        "layout": {"randomSeed": seed, "improvedLayout": True},
        "interaction": {"hover": False, "navigationButtons": False},
        "edges": {"smooth": False},
        "physics": {"enabled": not static, "solver": "barnesHut",
                    "barnesHut": {"gravity": -90000, "centralGravity": 0.15, "springLength": 480,
                                  "springConstant": 0.03, "damping": 0.5, "avoidOverlap": 1},
                    "stabilization": {"enabled": True, "iterations": 2500, "fit": True},
                    "minVelocity": 0.5}}))


def structured_layout(net: Network, font: int):
    """Deterministic layout: recipe in the centre, ingredients on arcs above it, the step chain in a row below,
    processes/utensils under the steps. Returns the canvas size (w, h) in px."""
    import math
    nodes = {n["id"]: n for n in net.nodes}
    col = lambda i: nodes[i].get("color")
    rec = next(i for i in nodes if col(i) == COL["Recipe"])
    ings = [i for i in nodes if col(i) == COL["Ingredient"]]
    steps = sorted((i for i in nodes if col(i) == COL["Step"]), key=lambda i: int(nodes[i]["label"].split()[-1]))
    unit = font * 11
    # ingredients: one fan of rays over the upper half-plane, evenly spaced in angle; the radius cycles through
    # three values so neighbouring edge labels (drawn at the edge midpoint) land at different distances
    n = len(ings)
    dang = 0.93 * math.pi / max(1, n)
    r0 = max(unit * 2.3, 290 / dang)
    for k, i in enumerate(ings):
        ang = math.pi * 0.035 + dang * (k + 0.5)
        radius = r0 * (1 + 0.3 * (k % 3))
        nodes[i]["x"], nodes[i]["y"] = -radius * math.cos(ang) * 1.2, -radius * math.sin(ang)
    step_y = unit * 1.9
    gap = max(unit * 1.5, 300)
    x0 = -gap * (len(steps) - 1) / 2
    for k, i in enumerate(steps):
        nodes[i]["x"], nodes[i]["y"] = x0 + k * gap, step_y
    nodes[rec]["x"], nodes[rec]["y"] = 0, 0
    use = defaultdict(list)
    for e in net.edges:
        if e["from"] in steps and e["to"] in nodes and col(e["to"]) in (COL["Process"], COL["Utensil"]):
            use[e["to"]].append(nodes[e["from"]]["x"])
    sep = unit * 0.95
    for kind, tiers in ((COL["Utensil"], [0.7]), (COL["Process"], [2.4, 3.4, 4.4])):
        order = sorted((i for i in use if col(i) == kind), key=lambda i: sum(use[i]) / len(use[i]))
        last = {}
        for k, i in enumerate(order):
            t = k % len(tiers)
            x = sum(use[i]) / len(use[i])
            if t in last and x < last[t] + sep:
                x = last[t] + sep
            if kind == COL["Utensil"] and k and x < nodes[order[k - 1]]["x"] + sep:
                x = nodes[order[k - 1]]["x"] + sep
            last[t] = x
            nodes[i]["x"], nodes[i]["y"] = x, step_y + unit * tiers[t]
    # food-category boxes sit just beyond their ingredient; cuisine/diet boxes sit beside the recipe
    for e in net.edges:
        if e["from"] in ings and e["to"] in nodes and col(e["to"]) == COL["Category"]:
            nodes[e["to"]]["x"], nodes[e["to"]]["y"] = nodes[e["from"]]["x"] * 1.3, nodes[e["from"]]["y"] * 1.3
    side = [i for i in nodes if "x" not in nodes[i]]
    for k, i in enumerate(side):
        nodes[i]["x"], nodes[i]["y"] = (-1 if k % 2 else 1) * unit * (1.6 + 1.3 * (k // 2)), unit * 0.8
    for n in nodes.values():
        n["fixed"] = True
        n["physics"] = False
    xs = [n["x"] for n in nodes.values()]
    ys = [n["y"] for n in nodes.values()]
    return int(max(xs) - min(xs) + unit * 2.2), int(max(ys) - min(ys) + unit * 1.6)


def freeze_after_layout(html: Path) -> None:
    """Switch physics off once stabilised and fit the graph, so a screenshot is static and deterministic."""
    js = ("<script>network.once('stabilizationIterationsDone',function(){network.setOptions({physics:false});"
          "network.fit({animation:false});document.title='READY';});</script>")
    t = html.read_text(encoding="utf-8")
    if "stabilization" not in t:  # static layout: nothing to settle
        js = "<script>network.fit({animation:false});</script>"
    t = t.replace("</body>", js + "</body>", 1).replace("<body>", '<body style="margin:0">', 1)
    t = re.sub(r"<center>\s*<h1>.*?</h1>\s*</center>", "", t, flags=re.S)
    html.write_text(t, encoding="utf-8")


def export_png(html: str, out: str, browser: str, w: int, h: int, scale: int) -> None:
    import subprocess
    from PIL import Image, ImageChops
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--screenshot={out}",
                    f"--window-size={w},{h}", f"--force-device-scale-factor={scale}", "--virtual-time-budget=60000",
                    "file://" + html], check=True, capture_output=True, timeout=300)
    im = Image.open(out).convert("RGB")
    im.paste((255, 255, 255), (0, 0, im.width, 6)), im.paste((255, 255, 255), (0, 0, 6, im.height))
    box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
    if box:
        pad = 30
        im = im.crop((max(0, box[0] - pad), max(0, box[1] - pad), min(im.width, box[2] + pad), min(im.height, box[3] + pad)))
    im.save(out)
    print("wrote", out, im.size)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overview", action="store_true", help="whole 3K KG: interactive map + big static image")
    ap.add_argument("--kg", default=str(ROOT / "knowledge_graph/triples/kg.nt"))
    ap.add_argument("--title")
    ap.add_argument("--recipe-id")
    ap.add_argument("--ingredient")
    ap.add_argument("--ontology", action="store_true")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "reports/kg_view.html"))
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--font-size", type=int, help="label font size in px (e.g. 28-36) for node and edge labels")
    ap.add_argument("--node-scale", type=float, default=1.0, help="multiply node sizes (recipe/process/utensil)")
    ap.add_argument("--canvas", default="2000x1300", help="page size WxH in px when --font-size is used")
    ap.add_argument("--structured", action="store_true", help="fixed, deterministic layout (no physics) with --font-size")
    ap.add_argument("--spring-length", type=int, default=140)
    ap.add_argument("--export-png", help="render the page to this PNG with headless Brave/Chrome, then crop white margins")
    ap.add_argument("--browser", default="/Applications/Brave Browser.app/Contents/MacOS/Brave Browser")
    ap.add_argument("--scale", type=float, default=2, help="device scale factor for --export-png")
    a = ap.parse_args()
    cw, ch = (int(x) for x in a.canvas.split("x"))
    net = Network(height=f"{ch}px" if a.font_size else "900px", width=f"{cw}px" if a.font_size else "100%", bgcolor="#FFFFFF", font_color="#14243F", directed=True,
                  cdn_resources="in_line")
    net.barnes_hut(gravity=-6000, spring_length=a.spring_length)
    if a.overview:
        g = load(Path(a.kg))
        overview_static(g, ROOT / "reports/kg_overview.png")
        overview_interactive(g, net)
        a.out = str(ROOT / "reports/kg_overview.html")
        if not a.no_open:
            import subprocess
            subprocess.run(["open", str(ROOT / "reports/kg_overview.png")], check=False)
    elif a.ontology:
        ontology_graph(net)
    else:
        g = load(Path(a.kg))
        if a.ingredient:
            ingredient_graph(g, a.ingredient, net)
        else:
            recipes = [s for s in g if s.startswith(FO + "recipe_") and g[s].get("hasStep")]
            if a.recipe_id:
                rid = a.recipe_id if a.recipe_id.startswith("recipe_") else f"recipe_{a.recipe_id}"
            elif a.title:
                rid = short(next(s for s in recipes if a.title.lower() in (g[s].get("title") or [""])[0].lower()))
            else:
                rid = short(random.Random(a.seed).choice(recipes))
            print("recipe:", rid, "-", (g[FO + rid].get("title") or [""])[0])
            recipe_graph(g, rid, net)
    if a.font_size:
        style_large(net, a.font_size, a.node_scale, a.seed, a.structured)
        if a.structured:
            cw, ch = structured_layout(net, a.font_size)
            net.width, net.height = f"{cw}px", f"{ch}px"
    net.write_html(a.out)
    if a.font_size:
        freeze_after_layout(Path(a.out))
    print("wrote", a.out)
    if a.export_png:
        export_png(a.out, a.export_png, a.browser, cw, ch, a.scale)
    if not a.no_open:
        webbrowser.open("file://" + a.out)


if __name__ == "__main__":
    main()
