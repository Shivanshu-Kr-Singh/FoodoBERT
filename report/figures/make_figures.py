"""Generate report figures. All numbers are copied from reports/*.md (see source notes per figure).
Run: python3 make_figures.py   (needs matplotlib only; no data files are loaded).
One style for all figures: DejaVu Sans, palette BLUE/ORANGE/GREEN/GREY/RED, model colours MCOL, dpi 200."""
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]  # .../BTP/BTP
W = 6.3  # inches, ~160 mm
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})

BLUE, ORANGE, GREEN, GREY, RED = "#4C78A8", "#F58518", "#54A24B", "#9D9D9D", "#E45756"
MODELS = ["BERT-base", "FoodoBERT-v1", "RecipeBERT", "CookBERT"]
MCOL = [GREY, BLUE, ORANGE, GREEN]


def box(ax, x, y, w, h, text, fc="#DCE6F2", ec="#33435C", fs=8.5, bold=False):
    p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                       fc=fc, ec=ec, lw=1)
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")
    return p


def arrow(ax, p1, p2, a, b, label=None, lx=0.5, off=(0, 0), fs=8, ls="-"):
    ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="-|>", lw=1, ls=ls, color="#222",
                patchA=a, patchB=b, shrinkA=0, shrinkB=0))
    if label:
        mx, my = p1[0] + (p2[0] - p1[0]) * lx + off[0], p1[1] + (p2[1] - p1[1]) * lx + off[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=fs, style="italic",
                bbox=dict(fc="white", ec="none", pad=0.8))


def canvas(h, xl, yl):
    fig, ax = plt.subplots(figsize=(W, h))
    ax.set_xlim(0, xl); ax.set_ylim(0, yl); ax.axis("off")
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
    return fig, ax


def save(fig, name):
    fig.savefig(HERE / name, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ---------- Fig 1: system overview ----------
def fig_overview():
    fig, ax = canvas(3.9, 12, 8)
    for y0, h, t, c in [(5.3, 2.5, "Track A: domain-adapted language model", "#EAF1FA"),
                        (2.6, 2.4, "Track B: ontology and knowledge graph", "#EDF6EA"),
                        (0.1, 2.2, "Neuro-symbolic integration", "#FBF0E3")]:
        ax.add_patch(FancyBboxPatch((0.1, y0), 11.8, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=c, ec="#888", lw=0.8))
        ax.text(0.3, y0 + h - 0.3, t, fontsize=9, fontweight="bold", va="center")
    a1 = box(ax, 1.6, 5.95, 2.8, 1.0, "Recipe2M+ corpus\n1,782,865 train docs")
    a2 = box(ax, 5.0, 5.95, 3.4, 1.0, "Continued MLM pretraining\n111,430 steps")
    a3 = box(ax, 8.3, 5.95, 2.4, 1.0, "FoodoBERT-v1\n(encoder)", bold=True)
    a4 = box(ax, 10.95, 5.95, 1.6, 1.0, "NER head\n4 types")
    arrow(ax, (1.6, 5.95), (5.0, 5.95), a1, a2); arrow(ax, (5.0, 5.95), (8.3, 5.95), a2, a3)
    arrow(ax, (8.3, 5.95), (10.95, 5.95), a3, a4)
    b1 = box(ax, 1.7, 3.2, 2.9, 1.0, "OWL ontology\nSHACL, HermiT", fc="#DDEFD8")
    b2 = box(ax, 5.2, 3.2, 3.2, 1.0, "Knowledge graph\n20K recipes, 3.39M triples", fc="#DDEFD8", fs=8)
    b3 = box(ax, 8.6, 3.2, 3.0, 1.0, "Links: USDA SR Legacy,\nFoodOn, schema.org", fc="#DDEFD8", fs=8)
    arrow(ax, (1.7, 3.2), (5.2, 3.2), b1, b2); arrow(ax, (5.2, 3.2), (8.6, 3.2), b2, b3)
    c2 = box(ax, 2.4, 0.85, 3.4, 1.0, "Constraint-repaired\nself-training loop", fc="#F9E1C2")
    c3 = box(ax, 6.3, 0.85, 3.6, 1.0, "Substitution, retrieval,\nAPI and demo", fc="#F9E1C2")
    c1 = box(ax, 10.2, 0.85, 3.4, 1.0, "Forward pipeline\ntext to triples", fc="#F9E1C2")
    arrow(ax, (10.95, 5.95), (10.6, 0.85), a4, c1, ls="--")
    arrow(ax, (1.7, 3.2), (2.4, 0.85), b1, c2, ls="--")
    arrow(ax, (5.2, 3.2), (6.3, 0.85), b2, c3, ls="--")
    save(fig, "fig_overview.pdf")


# ---------- Fig 2: loss curve (reuse existing image) ----------
def fig_loss():
    shutil.copy(REPO / "reports/figures/week8_loss_curve.png", HERE / "fig_loss_curve.png")


# ---------- Fig 3: zero-shot retrieval ----------
def fig_retrieval():
    # reports/phase1_probes.md, title->instructions / ingredients->instructions / title->ingredients
    mrr = {"title→instructions": [0.0180, 0.1060, 0.0617, 0.0355],
           "ingredients→instructions": [0.0298, 0.1043, 0.0969, 0.1145],
           "title→ingredients": [0.0465, 0.1356, 0.1043, 0.0635]}
    r1 = [0.0060, 0.0500, 0.0260, 0.0130]  # title->instructions R@1
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.7), gridspec_kw={"width_ratios": [2.3, 1]})
    n = len(mrr); bw = 0.2
    for i, m in enumerate(MODELS):
        xs = [k + (i - 1.5) * bw for k in range(n)]
        vals = [v[i] for v in mrr.values()]
        a.bar(xs, vals, bw, color=MCOL[i], label=m)
        for x, v in zip(xs, vals):
            a.text(x, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    a.set_xticks(range(n)); a.set_xticklabels([k.replace("→", "\n→ ") for k in mrr], fontsize=8)
    a.set_ylabel("MRR"); a.set_ylim(0, 0.19); a.set_title("Zero-shot MRR (2,000 recipes)")
    a.legend(ncol=2, loc="upper left", frameon=False)
    b.bar(range(4), r1, 0.7, color=MCOL)
    for x, v in enumerate(r1):
        b.text(x, v + 0.0015, f"{v:.3f}", ha="center", fontsize=7.5)
    b.set_xticks(range(4)); b.set_xticklabels(["BERT-\nbase", "Foodo-\nBERT", "Recipe-\nBERT", "Cook-\nBERT"], fontsize=8)
    b.set_ylim(0, 0.062); b.set_ylabel("R@1"); b.set_title("R@1, title→instr.")
    for ax_ in (a, b):
        ax_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_retrieval.pdf")


# ---------- Fig 4: few-shot NER ----------
def fig_fewshot():
    # evaluation/final_results.md 1.2 (reports/phase1_gold_kfold.md)
    d = {"BERT-base": ([0.7722, 0.9056, 0.9362], [0.0319, 0.0100, 0.0096]),
         "FoodoBERT-v1": ([0.7367, 0.9358, 0.9637], [0.0365, 0.0081, 0.0071]),
         "RecipeBERT": ([0.7034, 0.9349, 0.9647], [0.0258, 0.0061, 0.0083]),
         "CookBERT": ([0.8152, 0.9450, 0.9661], [0.0276, 0.0047, 0.0075])}
    fig, ax = plt.subplots(figsize=(W, 2.8))
    bw = 0.2
    for i, m in enumerate(MODELS):
        xs = [k + (i - 1.5) * bw for k in range(3)]
        ax.bar(xs, d[m][0], bw, yerr=d[m][1], capsize=2, color=MCOL[i], label=m, error_kw={"lw": 0.8})
        for x, v, e in zip(xs, d[m][0], d[m][1]):
            ax.text(x, v + e + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(range(3)); ax.set_xticklabels(["100", "300", "800"])
    ax.set_xlabel("Gold training sentences"); ax.set_ylabel("Micro F1 (mean ± sd)")
    ax.set_ylim(0.6, 1.07); ax.legend(ncol=4, loc="upper left", frameon=False, fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_fewshot.pdf")


# ---------- Fig 5: ontology schema ----------
def fig_ontology():
    fig, ax = canvas(4.7, 12, 8.2)
    C = "#DCE6F2"
    rec = box(ax, 1.7, 4.0, 2.6, 0.9, "Recipe", fc="#C9DAF0", bold=True)
    dia = box(ax, 1.7, 6.2, 2.9, 0.9, "DietaryAttribute")
    cui = box(ax, 1.7, 1.8, 2.6, 0.9, "Cuisine")
    spec = box(ax, 5.6, 6.4, 3.9, 0.9, "IngredientSpecification", fc="#F9E1C2", bold=True)
    ing = box(ax, 10.7, 6.4, 2.2, 0.9, "Ingredient", fc="#C9DAF0", bold=True)
    cat = box(ax, 10.7, 4.9, 2.2, 0.9, "FoodCategory")
    st = box(ax, 5.6, 4.9, 3.0, 0.9, "IngredientState")
    unit = box(ax, 5.6, 7.7, 1.6, 0.6, "Unit", fs=8)
    step = box(ax, 5.6, 3.0, 2.6, 0.9, "CookingStep", fc="#C9DAF0", bold=True)
    proc = box(ax, 10.7, 3.0, 2.2, 0.9, "CookingProcess")
    ute = box(ax, 10.7, 1.4, 2.2, 0.9, "Utensil")
    vd = box(ax, 5.2, 0.8, 4.6, 1.0, "VeganRecipe, VegetarianRecipe,\nGlutenFreeRecipe, NonVeganRecipe", fc="#DDEFD8", fs=8)
    arrow(ax, (1.7, 4), (1.7, 6.2), rec, dia, "hasDietaryAttribute", 0.5)
    arrow(ax, (1.7, 4), (1.7, 1.8), rec, cui, "belongsToCuisine", 0.5)
    arrow(ax, (1.7, 4), (5.6, 6.4), rec, spec, "hasIngredient", 0.42, (-0.3, 0.35))
    arrow(ax, (5.6, 6.4), (10.7, 6.4), spec, ing, "refersToIngredient", 0.5, (0.0, 0.4))
    arrow(ax, (10.7, 4.9), (10.7, 6.4), cat, ing, "subClassOf", 0.5)
    arrow(ax, (5.6, 6.4), (5.6, 4.9), spec, st, "hasState", 0.5, (0.55, 0))
    arrow(ax, (5.6, 6.4), (5.6, 7.7), spec, unit, "hasUnit", 0.5, (0.6, 0.0))
    arrow(ax, (1.7, 4), (5.6, 3.0), rec, step, "hasStep", 0.5)
    arrow(ax, (5.6, 3.0), (5.6, 4.9), step, st, "resultsInState", 0.5, (0.85, 0))
    arrow(ax, (5.6, 3.0), (10.7, 3.0), step, proc, "usesProcess", 0.5, (0.0, 0.4))
    arrow(ax, (5.6, 3.0), (10.7, 1.4), step, ute, "usesUtensil", 0.55)
    arrow(ax, (5.2, 0.8), (1.7, 4.0), vd, rec, "subClassOf", 0.5, (-0.4, 0.0), fs=8)
    save(fig, "fig_ontology.pdf")


# ---------- Fig 6: forward pipeline ----------
def fig_pipeline():
    fig, ax = canvas(2.6, 12, 6.2); ax.set_ylim(0.8, 6.2)
    r1 = [("Recipe text\n(ingredient lines,\nsteps)", 1.5), ("NER head\nFoodoBERT-v1\n(4 entity types)", 4.6),
          ("Normalise and\nmerge spans", 7.6), ("RDF triples\n(ontology schema)", 10.5)]
    ps = []
    for t, x in r1:
        ps.append(box(ax, x, 5.0, 2.6, 1.7, t, fc="#DCE6F2"))
    for i in range(3):
        arrow(ax, (r1[i][1], 5.0), (r1[i + 1][1], 5.0), ps[i], ps[i + 1])
    l = [("KG link\n92.6%", 4.6), ("USDA link\n78.7%", 7.6), ("Process link\n91.2%", 10.5)]
    qs = [box(ax, x, 1.7, 2.7, 1.5, t, fc="#DDEFD8") for t, x in l]
    for q, (t, x) in zip(qs, l):
        arrow(ax, (10.5, 5.0), (x, 1.7), ps[3], q)
    ax.text(1.5, 1.7, "200 held-out\nrecipes,\n38,362\ntriples", ha="center", va="center", fontsize=8)
    save(fig, "fig_pipeline.pdf")


# ---------- Fig 7: feedback loop (gold F1 per iteration + violations) ----------
def fig_loop():
    # reports/week13_gpu_rerun.md, mean +- sd over 3 seeds; violations = high-confidence (>0.9), mean of 3 seeds
    it = [0, 1, 2, 3]
    cm = [0.6211, 0.6381, 0.6406, 0.6435]; cs = [0.0, 0.0023, 0.0026, 0.0043]
    pm = [0.6211, 0.6245, 0.6286, 0.6297]; ps = [0.0, 0.0022, 0.0030, 0.0040]
    vc = [1081, 24, 18]; vp = [1081, 1123, 1114]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W, 2.7), gridspec_kw={"width_ratios": [1.25, 1]})
    ax.errorbar(it, cm, cs, marker="o", capsize=3, color=BLUE, label="Constrained (rule-repaired labels)")
    ax.errorbar(it, pm, ps, marker="s", capsize=3, color=ORANGE, label="Plain self-training")
    for x, v in zip(it[1:], cm[1:]):
        ax.text(x, v + 0.0025, f"{v:.4f}", ha="center", fontsize=7, color=BLUE)
    for x, v in zip(it[1:], pm[1:]):
        ax.text(x, v - 0.0075, f"{v:.4f}", ha="center", fontsize=7, color=ORANGE)
    ax.set_xticks(it); ax.set_xlabel("Self-training iteration"); ax.set_ylabel("Gold micro F1 (mean ± sd, 3 seeds)")
    ax.set_ylim(0.612, 0.652); ax.legend(frameon=False, loc="upper left", fontsize=7); ax.set_title("Gold F1")
    xs = [1, 2, 3]
    bx.bar([x - 0.2 for x in xs], vc, 0.4, color=BLUE, label="Constrained")
    bx.bar([x + 0.2 for x in xs], vp, 0.4, color=ORANGE, label="Plain")
    for x, a, b in zip(xs, vc, vp):
        bx.text(x - 0.2, a * 1.15, f"{a:,}", ha="center", fontsize=6.5); bx.text(x + 0.2, b * 1.15, f"{b:,}", ha="center", fontsize=6.5)
    bx.set_yscale("log"); bx.set_ylim(5, 40000); bx.set_xticks(xs); bx.set_xlabel("Iteration (pool before training)")
    bx.set_ylabel("High-confidence violations"); bx.set_title("Rule violations (log scale)"); bx.legend(frameon=False, fontsize=7, loc="upper right", ncol=2)
    fig.tight_layout()
    save(fig, "fig_loop.pdf")
# ---------- Fig 8: KG link prediction ----------
def fig_kg():
    # reports/week13_gpu_rerun.md (MRR per relation; before/after longer training), experiments/kg_embeddings/results.json
    rel = ["containsIngredient", "hasDietaryAttribute", "recipeUsesProcess"]
    d = {"RotatE": ([0.097, 0.489, 0.188], BLUE), "ComplEx": ([0.035, 0.314, 0.098], ORANGE),
         "Popularity baseline": ([0.127, 0.906, 0.271], GREY)}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W, 2.8), gridspec_kw={"width_ratios": [2.1, 1]})
    bw = 0.26
    for i, (k, (v, c)) in enumerate(d.items()):
        xs = [j + (i - 1) * bw for j in range(3)]
        ax.bar(xs, v, bw, color=c, label=k)
        for x, y in zip(xs, v):
            ax.text(x, y + 0.012, f"{y:.3f}", ha="center", fontsize=6.5, rotation=90)
    ax.set_xticks(range(3)); ax.set_xticklabels(["contains-\nIngredient", "hasDietary-\nAttribute", "recipeUses-\nProcess"], fontsize=7.5)
    ax.set_ylabel("MRR (test triples)"); ax.set_ylim(0, 1.12); ax.legend(frameon=False, loc="upper left", fontsize=7)
    ax.set_title("Per relation, after longer training")
    bw = 0.36
    for i, (lab, vals, c) in enumerate([("40 epochs", [0.034, 0.0003], LIGHT), ("long run", [0.173, 0.088], BLUE)]):
        xs = [j + (i - 0.5) * bw for j in range(2)]
        bx.bar(xs, vals, bw, color=c, label=lab)
        for x, y in zip(xs, vals):
            bx.text(x, y + 0.004, f"{y:.3f}" if y >= 0.001 else f"{y:.4f}", ha="center", fontsize=7)
    bx.set_xticks(range(2)); bx.set_xticklabels(["RotatE\n(40 vs 300 ep)", "ComplEx\n(40 vs 150 ep)"], fontsize=7.5)
    bx.set_ylabel("Overall MRR"); bx.set_ylim(0, 0.21); bx.legend(frameon=False, fontsize=7, loc="upper right"); bx.set_title("Before / after")
    fig.tight_layout()
    save(fig, "fig_kg_linkpred.pdf")
# ---------- helpers for new figures ----------
LIGHT, PURPLE = "#B9CBE0", "#B279A2"
def gbars(ax, groups, series, colors, labels, yerr=None, fs=6.5, fmt="{:.3f}", rot=90, width=None, pad=0.01):
    """Grouped bars with value labels. series[i][g] = value of series i in group g."""
    n = len(series); bw = width or 0.8 / n
    for i, vals in enumerate(series):
        xs = [g + (i - (n - 1) / 2) * bw for g in range(len(groups))]
        err = yerr[i] if yerr else None
        ax.bar(xs, vals, bw, yerr=err, capsize=2, color=colors[i], label=labels[i], error_kw={"lw": 0.8})
        for k, (x, v) in enumerate(zip(xs, vals)):
            e = err[k] if err else 0
            ax.text(x, v + e + pad, fmt.format(v), ha="center", va="bottom", fontsize=fs, rotation=rot)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups)
# ---------- Fig 9: per-entity NER F1 ----------
def fig_ner_entity():
    # evaluation/final_results.md 1.1 (reports/phase1_significance.md), gold test 1000 sentences, 3 seeds
    grp = ["micro F1", "macro F1", "INGREDIENT", "PROCESS", "STATE", "UTENSIL"]
    d = [[0.6169, 0.5956, 0.6335, 0.5665, 0.4224, 0.7602], [0.6121, 0.5921, 0.6222, 0.5662, 0.4178, 0.7621],
         [0.6145, 0.5946, 0.6279, 0.5658, 0.4224, 0.7623], [0.6153, 0.5938, 0.6307, 0.5656, 0.4178, 0.7613]]
    fig, ax = plt.subplots(figsize=(W, 2.7))
    gbars(ax, grp, d, MCOL, MODELS, fs=6, pad=0.008)
    ax.axvline(1.5, color="#bbb", lw=0.8, ls="--")
    ax.set_ylim(0.3, 0.9); ax.set_ylabel("Strict span F1"); ax.legend(ncol=4, frameon=False, loc="upper left", fontsize=7.5)
    fig.tight_layout(); save(fig, "fig_ner_entity.pdf")
# ---------- Fig 10: cuisine accuracy ----------
def fig_cuisine():
    # evaluation/final_results.md 1.3 (reports/phase1_significance.md): mean +- sd over 3 seeds; weak keyword labels
    acc = [0.8543, 0.8680, 0.8583, 0.8673]; sd = [0.0063, 0.0050, 0.0012, 0.0039]
    fig, ax = plt.subplots(figsize=(W * 0.6, 2.6))
    ax.bar(range(4), acc, 0.65, yerr=sd, capsize=3, color=MCOL, error_kw={"lw": 1})
    for x, a, e in zip(range(4), acc, sd):
        ax.text(x, a + e + 0.002, f"{a:.4f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["BERT-\nbase", "Foodo-\nBERT-v1", "Recipe-\nBERT", "Cook-\nBERT"], fontsize=8)
    ax.set_ylim(0.82, 0.885); ax.set_ylabel("Accuracy (mean ± sd, 3 seeds)")
    ax.set_title("Cuisine accuracy (weak labels)", fontsize=8.5)
    fig.tight_layout(); save(fig, "fig_cuisine.pdf")
# ---------- Fig 11: MLM accuracy and perplexity ----------
def fig_mlm():
    # evaluation/final_results.md 1.4 (reports/comparison_v2.md), 2000 val docs, FoodoBERT-v1's own text format
    ppl = [346.15, 2.31, 14.17, 17.13]; acc = [0.1749, 0.7992, 0.5277, 0.5036]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W * 0.85, 2.5))
    lab = ["BERT-\nbase", "Foodo-\nBERT-v1", "Recipe-\nBERT", "Cook-\nBERT"]
    b.bar(range(4), acc, 0.65, color=MCOL); a.bar(range(4), ppl, 0.65, color=MCOL)
    for x, v in enumerate(acc): b.text(x, v + 0.015, f"{v:.3f}", ha="center", fontsize=7.5)
    for x, v in enumerate(ppl): a.text(x, v * 1.12, f"{v:.2f}", ha="center", fontsize=7.5)
    a.set_yscale("log"); a.set_ylim(1, 1200); a.set_ylabel("Perplexity (log scale, lower is better)"); a.set_title("Perplexity")
    b.set_ylim(0, 0.95); b.set_ylabel("Top-1 masked-word accuracy"); b.set_title("Top-1 accuracy")
    for ax in (a, b): ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=7.5)
    fig.tight_layout(); save(fig, "fig_mlm.pdf")
# ---------- Fig 12: significance forest plot ----------
def fig_forest():
    # NER/cuisine: reports/phase1_significance.md (evaluation/final_results.md 1.1, 1.3); retrieval: reports/phase1_probes.md title->instructions
    pairs = ["BERT − Foodo", "BERT − Recipe", "BERT − Cook", "Foodo − Recipe", "Foodo − Cook", "Recipe − Cook"]
    ner = [(0.0049, 0.0018, 0.0080), (0.0024, -0.0009, 0.0059), (0.0016, -0.0015, 0.0047),
           (-0.0025, -0.0054, 0.0003), (-0.0032, -0.0062, -0.0006), (-0.0008, -0.0037, 0.0023)]
    cui = [(-0.0137, -0.0206, -0.0060), (-0.0040, -0.0110, 0.0034), (-0.0130, -0.0207, -0.0050),
           (0.0097, 0.0030, 0.0157), (0.0007, -0.0063, 0.0073), (-0.0090, -0.0163, -0.0020)]
    ret = [(-0.0880, -0.0977, -0.0788), (-0.0437, -0.0513, -0.0365), (-0.0175, -0.0230, -0.0118),
           (0.0443, 0.0357, 0.0532), (0.0705, 0.0611, 0.0796), (0.0262, 0.0189, 0.0336)]
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.7), sharey=True)
    for ax, data, t in zip(axs, (ner, cui, ret), ("NER micro F1", "Cuisine accuracy", "Retrieval MRR (title→instr.)")):
        for k, (m, lo, hi) in enumerate(data):
            sig = lo > 0 or hi < 0; c = RED if sig else GREY
            ax.plot([lo, hi], [k, k], color=c, lw=2); ax.plot(m, k, "o", color=c, ms=5)
            ax.text(m, k + 0.42, f"{m:+.4f}", fontsize=6, ha="center", color="#333")
        ax.axvline(0, color="#333", lw=0.8, ls="--"); ax.set_title(t, fontsize=8); ax.set_xlabel("Δ (A − B) with 95% CI", fontsize=7.5)
        ax.tick_params(axis="x", labelsize=6.5)
    axs[0].set_yticks(range(6)); axs[0].set_yticklabels(pairs, fontsize=7.5); axs[0].set_ylim(5.8, -0.6)
    axs[2].plot([], [], color=RED, lw=2, label="CI excludes 0 (significant)"); axs[2].plot([], [], color=GREY, lw=2, label="CI includes 0")
    fig.legend(*axs[2].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, "fig_forest.pdf")
# ---------- Fig 13: Phase 3 contrastive arms ----------
def fig_phase3():
    # evaluation/final_results.md section 2 (reports/comparison_v2.md, phase3_p0.md, phase3_p1.md); single seed 42 per arm
    arms = ["Foodo\nMLM\ncontrol", "Foodo\n+contr.", "Cook\n+contr.", "BERT\n+contr.", "Foodo\nP2"]
    mrr = [0.1387, 0.6988, 0.7022, 0.6689, 0.0500]; ner = [0.7340, 0.6800, 0.7354, 0.7515, 0.7212]
    cols = [GREY, BLUE, GREEN, ORANGE, PURPLE]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.8))
    for ax, v, yl, lim, fm in ((a, mrr, "Title→instructions MRR", 0.85, "{:.3f}"), (b, ner, "Few-shot NER micro F1 (100 sent.)", 0.85, "{:.3f}")):
        ax.bar(range(5), v, 0.65, color=cols)
        for x, y in enumerate(v): ax.text(x, y + 0.01, fm.format(y), ha="center", fontsize=7.5)
        ax.set_xticks(range(5)); ax.set_xticklabels(arms, fontsize=7); ax.set_ylabel(yl, fontsize=8); ax.set_ylim(0, lim)
    b.set_ylim(0.6, 0.8); b.axhline(0.7340, color=GREY, ls="--", lw=0.8)
    a.set_title("Retrieval (higher is better)", fontsize=8.5); b.set_title("Few-shot NER (dashed: control)", fontsize=8.5)
    fig.tight_layout(); save(fig, "fig_phase3.pdf")
# ---------- Fig 14: Week 9 order-aware results ----------
def fig_week9():
    # reports/week9_oa_results.md: section 2 (step-shuffle drift, whole recipe), section 6 (CaT-Bench macro F1), section 4 (few-shot NER)
    names = ["v1", "ctrl", "P1", "A1", "A2", "A3", "A4"]
    drift = [0.068, 0.062, 0.036, 0.513, 0.737, 0.602, 0.074]
    cat = [0.807, 0.795, 0.801, 0.800, 0.800, 0.797, 0.805]
    fs_ = {"MLM control": ([0.734, 0.935, 0.964], GREY), "P1 contrastive": ([0.680, 0.925, 0.961], BLUE),
           "A1": ([0.682, 0.930, 0.964], ORANGE), "A2": ([0.747, 0.939, 0.965], GREEN), "A4": ([0.746, 0.940, 0.967], PURPLE)}
    cc = [GREY, GREY, BLUE, ORANGE, GREEN, "#C9A66B", PURPLE]
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.7), gridspec_kw={"width_ratios": [1.1, 1.1, 1.2]})
    a, b, c = axs
    a.bar(range(7), drift, 0.7, color=cc)
    for x, v in enumerate(drift): a.text(x, v + 0.015, f"{v:.3f}", ha="center", fontsize=6.5, rotation=90)
    a.set_ylim(0, 0.95); a.set_ylabel("Step-shuffle drift (median)"); a.set_title("Order sensitivity", fontsize=8.5); a.set_xlabel("v1=FoodoBERT-v1, ctrl=MLM control,\nP1=contrastive", fontsize=6)
    b.bar(range(7), cat, 0.7, color=cc)
    for x, v in enumerate(cat): b.text(x, v + 0.0015, f"{v:.3f}", ha="center", fontsize=6.5, rotation=90)
    b.set_ylim(0.78, 0.83); b.set_ylabel("CaT-Bench macro F1"); b.set_title("Step dependency", fontsize=8.5)
    for ax in (a, b): ax.set_xticks(range(7)); ax.set_xticklabels(names, fontsize=6.5)
    n = len(fs_); bw = 0.8 / n
    for i, (k, (v, col)) in enumerate(fs_.items()):
        c.bar([g + (i - (n - 1) / 2) * bw for g in range(3)], v, bw, color=col, label=k)
    c.set_ylim(0.6, 1.05); c.set_xticks(range(3)); c.set_xticklabels(["100", "300", "800"]); c.set_xlabel("Gold training sentences")
    c.set_ylabel("Few-shot NER micro F1"); c.set_title("Few-shot NER", fontsize=8.5); c.legend(frameon=False, fontsize=6, ncol=3, loc="upper center", columnspacing=0.8, handlelength=1)
    fig.tight_layout(); save(fig, "fig_week9.pdf")
# ---------- Fig 15: ontology class hierarchy ----------
def fig_class_tree():
    # ontology/classes.md (generated from src/kg/ontology.py); leaf order as in the table
    fig, ax = canvas(3.6, 12, 7.2)
    def _unused(root, rx, ry, kids, kx, c1, c2, step=0.42, fs=6.8):
        r = box(ax, rx, ry, 2.2, 0.55, root, fc=c1, bold=True, fs=7.5)
        for i, k in enumerate(kids):
            y = ry - 0.8 - i * step
            ax.plot([rx - 1.0, rx - 1.0, kx - 0.7], [ry - 0.28, y, y], color="#666", lw=0.8)
            ax.text(kx - 0.6, y, k, va="center", fontsize=fs)
    # FoodCategory subtree
    box(ax, 2.4, 6.6, 3.8, 0.6, "Ingredient > FoodCategory", fc="#C9DAF0", bold=True, fs=7)
    ax.text(0.2, 5.9, "AnimalProduct", fontsize=7.5, fontweight="bold"); ax.text(0.2, 5.5, "Meat, Seafood, Dairy, Egg,\nHoney, AnimalDerivedOther", fontsize=6.8, va="top")
    ax.text(0.2, 4.4, "PlantProduct", fontsize=7.5, fontweight="bold"); ax.text(0.2, 4.0, "Fruit, Vegetable, Grain, Legume,\nNutSeed, OilFat, SpiceHerb,\nSweetener, Condiment, Beverage,\nBakingIngredient", fontsize=6.8, va="top")
    ax.text(0.2, 2.5, "OtherFood (fallback)", fontsize=7.5, fontweight="bold")
    ax.text(0.2, 1.9, "Also: GlutenSource, GlutenFreeIngredient,\nNonVegetarianIngredient", fontsize=6.8, va="top")
    box(ax, 6.3, 6.6, 2.4, 0.6, "Recipe", fc="#C9DAF0", bold=True, fs=7.5)
    ax.text(5.1, 5.9, "VeganRecipe, VegetarianRecipe,\nGlutenFreeRecipe, NonVeganRecipe", fontsize=6.8, va="top")
    box(ax, 6.3, 4.5, 2.8, 0.6, "CookingProcess", fc="#C9DAF0", bold=True, fs=7.5)
    ax.text(5.1, 3.8, "9 technique families: Cutting, DryHeat,\nFatCooking, Finishing, HeatControl, Mixing,\nMoistHeat, Preparation, Texture", fontsize=6.8, va="top")
    box(ax, 10.2, 6.6, 3.2, 0.6, "Other top-level classes", fc="#F9E1C2", bold=True, fs=7.5)
    ax.text(8.7, 5.9, "IngredientSpecification, IngredientState,\nCookingStep, StateTransition, Cuisine,\nDietaryAttribute, Utensil, Unit,\nNutrient, NutrientAmount", fontsize=6.8, va="top")
    ax.set_xlim(0, 12); ax.set_ylim(1.2, 7.1)
    save(fig, "fig_class_tree.pdf")
# ---------- Fig 16: KG ingredient categories ----------
def fig_kg_categories():
    # knowledge_graph/kg_stats.json ingredient_category_counts (20K-recipe KG, 27,027 ingredients)
    c = {"Meat": 2499, "Fruit": 2589, "Condiment": 862, "Honey": 129, "Beverage": 884, "SpiceHerb": 3095, "Grain": 2160,
         "Dairy": 2791, "Vegetable": 2853, "NutSeed": 668, "OtherFood": 4609, "Egg": 349, "Sweetener": 944, "Legume": 619,
         "OilFat": 660, "AnimalDerivedOther": 130, "BakingIngredient": 585, "Seafood": 601}
    items = sorted(c.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(W * 0.75, 3.0))
    cols = [RED if k == "OtherFood" else BLUE for k, _ in items]
    ax.barh([k for k, _ in items], [v for _, v in items], color=cols)
    for y, (k, v) in enumerate(items): ax.text(v + 40, y, f"{v:,}", va="center", fontsize=7)
    ax.set_xlim(0, 5400); ax.set_xlabel("Distinct ingredients (total 27,027)"); ax.tick_params(axis="y", labelsize=7.5)
    fig.tight_layout(); save(fig, "fig_kg_categories.pdf")
# ---------- Fig 17: forward pipeline rates ----------
def fig_forward_rates():
    # evaluation/final_results.md 4.1 (reports/week13_forward_pipeline.md), 200 held-out recipes, NER model F1 0.6114
    fig, (a, b) = plt.subplots(1, 2, figsize=(W * 0.85, 2.5), gridspec_kw={"width_ratios": [1, 1.1]})
    r = [92.6, 78.7, 91.2]
    a.bar(range(3), r, 0.6, color=[BLUE, ORANGE, GREEN])
    for x, v in enumerate(r): a.text(x, v + 1.5, f"{v}%", ha="center", fontsize=8)
    a.set_xticks(range(3)); a.set_xticklabels(["KG link", "USDA link", "Process\nlink"], fontsize=7.5)
    a.set_ylim(0, 108); a.set_ylabel("Link rate (%)"); a.set_title("Link rates", fontsize=8.5)
    e = {"INGREDIENT": 2586, "PROCESS": 1989, "UTENSIL": 656, "STATE": 513}
    b.bar(range(4), list(e.values()), 0.6, color=BLUE)
    for x, v in enumerate(e.values()): b.text(x, v + 40, f"{v:,}", ha="center", fontsize=8)
    b.set_xticks(range(4)); b.set_xticklabels(list(e), fontsize=6.5); b.set_ylim(0, 3000); b.set_ylabel("Extracted entities (total 5,744)", fontsize=8)
    b.set_title("Entities by type", fontsize=8.5)
    fig.tight_layout(); save(fig, "fig_forward_rates.pdf")
# ---------- Fig 18: honesty checks ----------
def fig_honesty():
    # evaluation/honesty_checks.md sections 2-4 (NER head foodobert_v1_ner_small, base micro F1 0.6114)
    pert = ["typos\n15%", "no\npunct.", "qty/unit\nnoise", "case\nchange"]; dlt = [-0.0516, -0.0354, -0.0056, 0.0]
    tax = {"correct": 1559, "missed": 1127, "spurious": 228, "boundary\nerror": 178, "type\nconfusion": 69, "boundary\n+ type": 28}
    conf = [0.2697, 0.3597, 0.4625, 0.5494, 0.6504, 0.7529, 0.8539, 0.9927]
    accb = [0.4, 0.3265, 0.5031, 0.5061, 0.5233, 0.6982, 0.6869, 0.8954]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W, 2.7), gridspec_kw={"width_ratios": [1, 1.15, 1]})
    a.bar(range(4), dlt, 0.6, color=[RED, RED, ORANGE, GREY])
    for x, v in enumerate(dlt): a.text(x, v - 0.003 if v < 0 else 0.002, f"{v:+.4f}", ha="center", va="top" if v < 0 else "bottom", fontsize=6.5)
    a.set_xticks(range(4)); a.set_xticklabels(pert, fontsize=6.5); a.set_ylim(-0.065, 0.01); a.set_ylabel("Change in micro F1"); a.set_title("Robustness", fontsize=8.5)
    tc = [GREEN, RED, ORANGE, ORANGE, ORANGE, ORANGE]
    b.barh(list(tax)[::-1], list(tax.values())[::-1], color=tc[::-1])
    for y, v in enumerate(list(tax.values())[::-1]): b.text(v + 20, y, f"{v:,}", va="center", fontsize=7)
    b.set_xlim(0, 1900); b.tick_params(axis="y", labelsize=6.5); b.set_xlabel("Gold/pred spans", fontsize=7.5); b.set_title("Error taxonomy", fontsize=8.5)
    c.plot([0, 1], [0, 1], color="#999", ls="--", lw=0.8, label="perfect")
    c.plot(conf, accb, "o-", color=BLUE, ms=4, label="model")
    c.set_xlabel("Mean confidence (bin)", fontsize=7.5); c.set_ylabel("Token accuracy", fontsize=7.5); c.legend(frameon=False, fontsize=7, loc="upper left")
    c.text(0.98, 0.04, "ECE 0.0979", ha="right", fontsize=7.5); c.set_title("Calibration", fontsize=8.5)
    fig.tight_layout(); save(fig, "fig_honesty.pdf")
if __name__ == "__main__":
    for f in (fig_overview, fig_loss, fig_retrieval, fig_fewshot, fig_ontology, fig_pipeline, fig_loop, fig_kg,
              fig_ner_entity, fig_cuisine, fig_mlm, fig_forest, fig_phase3, fig_week9, fig_class_tree,
              fig_kg_categories, fig_forward_rates, fig_honesty):
        f()
    print("done")
