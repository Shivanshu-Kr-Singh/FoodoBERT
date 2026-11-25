"""Assemble reports/week9_oa_results.md from the Week 9 result files.

Run on the machine that has the results (the GPU server), after
scripts/run_week9_oa_eval_gpu.sh has finished:
    .venv-gpu/bin/python notebooks/24_week9_report.py
Missing pieces are reported as "not run", never silently skipped.
The numbers and the pass/fail lines are generated; interpretation is written
by hand below the generated tables (section "Interpretation").
"""
import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
R = root / "reports"

NEW = {"foodobert_oa_a1": "A1 method", "foodobert_oa_a2_cookbert": "A2 CookBERT+method",
       "foodobert_oa_a3_nosalience": "A3 no salience", "foodobert_oa_a4_salience_mlm": "A4 salience MLM only"}
CTRL = {"foodobert_p1_mlm_control": "P1 MLM control", "foodobert_p1_contrastive": "P1 contrastive",
        "cookbert_p1_contrastive": "P1 CookBERT contrastive"}
P1C, P1M = "foodobert_p1_contrastive", "foodobert_p1_mlm_control"
ARM_KEY = {"oa_a1": "foodobert_oa_a1", "oa_a2": "foodobert_oa_a2_cookbert",
           "oa_a3": "foodobert_oa_a3_nosalience", "oa_a4": "foodobert_oa_a4_salience_mlm"}


def jl(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def f(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def ci(r):
    return f"{r['diff_point']:+.3f} [{r['diff_ci_low']:+.3f}, {r['diff_ci_high']:+.3f}]" + (" *" if r["significant"] else "")


out: list[str] = []
w = out.append
w("# Week 9 — Order-aware FoodoBERT: results")
w("")
w("`*` = the 95% paired-bootstrap interval of the difference excludes 0. Diffs are (row model) − (reference).")
w("Reference models were trained earlier (P1) with the same data, steps, batch sizes, lr and seed.")
w("")

# ── 1 training ────────────────────────────────────────────────────────────────
tr = jl(R / "week9_oa_train.json") or {}
p1 = (jl(R / "phase3_p1.json") or {}).get("results", {})
w("## 1. Training (final validation, 10k steps)")
w("")
w("| arm | val MLM loss (plain masks) | val title→instr MRR | val order MRR (chance 0.457) | SOP acc dep / weak / marker | steps/s | wall h |")
w("|---|---|---|---|---|---|---|")
for a, lab in {"oa_a1": "A1", "oa_a2": "A2", "oa_a3": "A3", "oa_a4": "A4"}.items():
    r = tr.get(a[3:]) or tr.get(a)
    if not r:
        w(f"| {lab} | not run | | | | | |")
        continue
    h = r["history"][-1]
    sop = " / ".join(f(h.get(k)) for k in ("sop_acc_dependent", "sop_acc_weak", "sop_acc_marker"))
    w(f"| {lab} | {f(h.get('val_mlm_loss'))} | {f(h.get('val_title_to_instr_mrr'))} | {f(h.get('val_order_mrr'))} | {sop if 'sop_acc_dependent' in h else '–'} | {f(r['steps_per_second'], 2)} | {f(r['wall_clock_seconds'] / 3600, 2)} |")
for a, lab in (("foodobert_mlm_control", "P1 MLM control"), ("foodobert_contrastive", "P1 contrastive")):
    if a in p1:
        h = p1[a]["history"][-1]
        w(f"| {lab} | {f(h['val_mlm_loss'])} | {f(h['val_title_to_instr_mrr'])} | not logged | – | {f(p1[a]['steps_per_second'], 2)} | {f(p1[a]['wall_clock_seconds'] / 3600, 2)} |")
w("")
w("Plain-mask val MLM loss is NOT a fair comparison for salience arms: they train on whole-entity masks only, the controls on token-level masks.")
w("")

# ── 2 order probe ─────────────────────────────────────────────────────────────
op = {p.stem: json.loads(p.read_text()) for p in sorted((R / "week9_order_probe").glob("*.json"))}
w("## 2. Order probe (500 test recipes; normalized drift = (1−cos)/(1−cos to nearest other recipe), median)")
w("")
w("| model | ingredient shuffle (whole) | step shuffle (whole) | adjacent swap (whole) | ingredient shuffle (ing view) | step shuffle (instr view) | MLM-PLL picks true order: full shuffle / adj swap | emb scorer: shuffle / adj |")
w("|---|---|---|---|---|---|---|---|")
for k, r in op.items():
    z = r.get("zeroshot_mlm", {})
    w(f"| {k} | {f(r['full_ing']['median_norm_drift'])} | {f(r['full_step']['median_norm_drift'])} | {f(r['full_adj']['median_norm_drift'])} | {f(r['ingview_ing']['median_norm_drift'])} | {f(r['instrview_step']['median_norm_drift'])} | {f(z.get('step', {}).get('acc'))} / {f(z.get('adj', {}).get('acc'))} | {f(r['zeroshot_emb']['step']['acc'])} / {f(r['zeroshot_emb']['adj']['acc'])} |")
w("")
if P1C in op:
    from src.evaluation.order_probe import compare_models
    for ref in (P1C, P1M):
        if ref not in op:
            continue
        w(f"### Paired differences vs `{ref}` (bootstrap over recipes)")
        w("")
        w("| model | metric | diff [95% CI] |")
        w("|---|---|---|")
        for k in NEW:
            if k in op:
                for name, r in compare_models(op[k], op[ref]).items():
                    if name.startswith(("drift:full", "drift:ingview", "drift:instrview", "mlm_acc", "emb_acc")):
                        w(f"| {k} | {r['metric']} | {ci(r)} |")
        w("")

# ── 3 retrieval + step order ──────────────────────────────────────────────────
nw = jl(R / "week9_oa_probes.json")
old = jl(R / "phase3_probes.json")
w("## 3. Retrieval (cross-view MRR) and step-order probe")
w("")
if nw and old:
    dirs = ["title->instructions", "ingredients->instructions", "title->ingredients"]
    w("| model | " + " | ".join(dirs) + " | step-order acc |")
    w("|---|---|---|---|---|")
    rows = {**{k: (old, k) for k in CTRL}, **{k: (nw, k) for k in NEW}}
    for k, (src, key) in rows.items():
        pm = src["retrieval"]["per_model"].get(key)
        so = src["step_order"]["per_model"].get(key)
        if pm:
            w(f"| {k} | " + " | ".join(f(pm[d]["mrr"]) for d in dirs) + f" | {f(so['accuracy'] if so else None)} |")
    w("")
    base = old["retrieval"]["per_model"][P1C]
    w("Criterion: cross-view MRR within −0.02 of `foodobert_p1_contrastive`:")
    w("")
    for k in NEW:
        pm = nw["retrieval"]["per_model"].get(k)
        if pm:
            d = {x: pm[x]["mrr"] - base[x]["mrr"] for x in dirs}
            ok = all(v >= -0.02 for v in d.values())
            w(f"- {k}: " + ", ".join(f"{x} {v:+.3f}" for x, v in d.items()) + f" → {'PASS' if ok else 'FAIL'}")
    w("")
else:
    w("not run")
    w("")

# ── 4 few-shot NER ────────────────────────────────────────────────────────────
nk = jl(R / "week9_oa_gold_kfold.json")
ok_ = jl(R / "phase3_gold_kfold.json")
w("## 4. Few-shot gold NER (5-fold, micro-F1 mean ± std over runs)")
w("")
if nk and ok_:
    w("| model | 100 | 300 | 800 |")
    w("|---|---|---|---|")
    allres = {**{k: ok_["results"].get(k) for k in CTRL}, **{k: nk["results"].get(k) for k in NEW}}
    for k, r in allres.items():
        if r:
            w(f"| {k} | " + " | ".join(
                f"{r['by_size'][s]['micro_f1']['mean']:.3f} ± {r['by_size'][s]['micro_f1']['std']:.3f}" for s in ("100", "300", "800")) + " |")
    w("")
    try:
        from src.evaluation.gold_kfold_pairs import compare_models as gk
        exp = root / "experiments"
        w("Paired bootstrap (micro-F1, same sentences), vs the two P1 references:")
        w("")
        w("| model | size | vs P1 contrastive | vs P1 MLM control |")
        w("|---|---|---|---|")
        for k in NEW:
            for s in (100, 300, 800):
                cells = []
                for ref in (P1C, P1M):
                    try:
                        cells.append(ci(gk(k, ref, s, experiments_dir=exp).as_dict()))
                    except Exception as e:  # missing predictions
                        cells.append(f"n/a ({type(e).__name__})")
                w(f"| {k} | {s} | {cells[0]} | {cells[1]} |")
        w("")
    except Exception as e:
        w(f"(paired NER comparison unavailable: {e})")
else:
    w("not run")
w("")

# ── 5 MLM eval ────────────────────────────────────────────────────────────────
mn, mo = jl(R / "week9_oa_mlm.json"), jl(R / "phase3_mlm.json")
w("## 5. Held-out MLM (whole-word masking, 2000 docs)")
w("")
if mn and mo:
    w("| model | eval loss | top-1 acc |")
    w("|---|---|---|")
    for r in [x for x in mo["results"] if x["model_key"] in CTRL] + mn["results"]:
        w(f"| {r['model_key']} | {f(r['eval_loss'], 4)} | {f(r['top1_accuracy'], 4)} |")
else:
    w("not run")
w("")

# ── 6 CaT-Bench ───────────────────────────────────────────────────────────────
cb = {p.stem: json.loads(p.read_text()) for p in sorted((R / "week9_catbench").glob("*.json"))
      if not p.stem.endswith("_smoke")}
w("## 6. CaT-Bench step dependency (fine-tuned encoders, recipe-grouped 5-fold, out-of-fold)")
w("")
w("Context: zero-shot LLMs reach F1 0.59 (0.73 with explanations), arXiv 2406.15823. Different protocol (fine-tuned encoder), so this is context only.")
w("Temporal consistency here = agreement of the predicted label between the two step presentations; analogue of the paper's metric, not identical.")
w("")
if cb:
    from src.evaluation.catbench import compare_catbench
    w("| model | macro F1 | accuracy | temporal consistency |" + (" ΔF1 vs P1 contrastive | Δconsistency |" if P1C in cb else ""))
    w("|---|---|---|---|" + ("---|---|" if P1C in cb else ""))
    for k, r in cb.items():
        extra = ""
        if P1C in cb:
            if k == P1C:
                extra = " – | – |"
            else:
                try:
                    c = compare_catbench(r, cb[P1C])
                    extra = f" {ci(c['macro_f1'])} | {ci(c['temporal_consistency'])} |"
                except ValueError:
                    extra = " n/a | n/a |"
        w(f"| {k} | {f(r['macro_f1_before'])} | {f(r['accuracy_before'])} | {f(r['consistency'])} |{extra}")
else:
    w("not run")
w("")

# ── 7 SOP noise ───────────────────────────────────────────────────────────────
w("## 7. SOP label-noise report (validation pairs)")
w("")
w("| arm | dependent acc (n) | weakly-independent acc (n) | marker-flagged acc (n) | mean p on weak pairs |")
w("|---|---|---|---|---|")
for a in ("a1", "a2", "a3"):
    r = tr.get(a) or tr.get(f"oa_{a}")
    if r and "sop_acc_dependent" in r["history"][-1]:
        h = r["history"][-1]
        w(f"| {a.upper()} | {f(h['sop_acc_dependent'])} ({h['sop_n_dependent']}) | {f(h['sop_acc_weak'])} ({h['sop_n_weak']}) | {f(h['sop_acc_marker'])} ({h['sop_n_marker']}) | {f(h.get('sop_weak_mean_p'))} |")
w("")
w("Weak pairs have soft target 0.5, so their accuracy is chance by construction; a mean p near 0.5 means the head learned to abstain there.")
w("")
w("## Known issues and caveats")
w("")
w("- `entity_salience.build_term_pattern` has an operator-precedence bug (lookbehind binds only to the first alternative, lookahead only to the last), so most terms match inside words. Training used `span_masking.SalienceSpanIndex` (word-boundary, longest match, ~30× faster than the 87k-alternative regex); `objectives.py` is unchanged.")
w("- Only 3.2% of salience-table terms have PMI > 0; most entity units get s=0 and the arm is mainly whole-entity masking. `add` has PMI 0 and `cook` (INGREDIENT) has PMI 0; logged, not fixed.")
w("- Salience arms train on whole-unit masks only; plain token-level MLM loss is therefore higher than the controls' (see §1, §5).")
w("- CaT-Bench: 288 recipes, 9,117 rows after removing duplicates and 5 label-conflicting pairs; labels are symmetric, so before/after presentations are built here.")
w("- Single seed per arm; differences smaller than the bootstrap intervals (which resample evaluation items, not training runs) should not be over-read.")
w("")
w("## Success criteria (generated; see Interpretation)")
w("")
w("INTERPRETATION_PLACEHOLDER")
(R / "week9_oa_results.md").write_text("\n".join(out) + "\n")
print("wrote", R / "week9_oa_results.md")
