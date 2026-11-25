"""Tests for the Phase-2 comparison-v1 report generator.

The point of these tests is to pin the aggregator to the EXACT JSON schemas
the Phase-1 runners emit, so the report is guaranteed to read real GPU-run
output the moment it lands — and to prove the "degrade gracefully on missing
sources" contract (any run absent → a `pending` line, never a crash or a
silent blank). The fixtures below mirror each runner's payload shape,
including the `json.dump(default=str)` quirk that stringifies int dict keys
(learning-curve sizes), which the aggregator must tolerate.

No torch, no models, no real reports — everything is synthetic JSON written to
a tmp reports dir.
"""

import json

from src.evaluation.comparison_report import (
    SRC_COOKBERT,
    SRC_GOLD_KFOLD,
    SRC_PROBES,
    SRC_SIGNIFICANCE,
    SRC_WEEK10,
    build_report,
    load_sources,
)

MODELS = ["bert_base", "foodobert_v1", "recipebert", "cookbert"]


# ──────────────────────────────────────────────────────────────────────────────
# Schema-faithful synthetic fixtures (match the Phase-1 runners' payloads)
# ──────────────────────────────────────────────────────────────────────────────

def _ms(mean, std=0.0, n=3):
    return {"mean": mean, "std": std, "n": n}


def _week10():
    """Shape of reports/week10_model_comparison.json -> aggregated[model]."""
    def agg(micro, cu_acc, ppl):
        return {
            "ner_micro_f1": _ms(micro), "ner_macro_f1": _ms(micro - 0.02),
            "ner_token_accuracy": _ms(0.84),
            "ner_per_label_f1": {
                "INGREDIENT": _ms(0.63), "PROCESS": _ms(0.57),
                "STATE": _ms(0.42), "UTENSIL": _ms(0.76),
            },
            "cuisine_accuracy": _ms(cu_acc), "cuisine_macro_f1": _ms(cu_acc - 0.01),
            "cuisine_micro_f1": _ms(cu_acc),
            "mlm": {"model_key": "x", "eval_loss": 0.83, "perplexity": ppl,
                    "top1_accuracy": 0.80, "n_docs": 2000},
        }
    return {"ran": True, "aggregated": {
        "bert_base": agg(0.6180, 0.859, 346.15),
        "foodobert_v1": agg(0.6127, 0.874, 2.31),
        "recipebert": agg(0.6161, 0.859, 14.17),
        "cookbert": agg(0.6143, 0.866, 17.13),
    }}


def _significance():
    """Shape of reports/phase1_significance.json."""
    def pair(a, b, diff, lo, hi, sig):
        return {"model_a": a, "model_b": b, "metric": "ner_micro_f1",
                "diff_point": diff, "diff_ci_low": lo, "diff_ci_high": hi,
                "significant": sig, "ci": 0.95}
    def mc(a, b, p):
        return {"model_a": a, "model_b": b, "p_value": p, "n_discordant": 20,
                "a_only_correct": 12, "b_only_correct": 8}
    return {
        "ci": 0.95, "n_resamples": 2000,
        "ner": {"n_pooled_sentences": 3000, "pairs": {
            "micro": [pair("bert_base", "foodobert_v1", 0.0053, -0.001, 0.011, False)]}},
        "cuisine": {"n_pooled_recipes": 3000,
                    "accuracy_pairs": [{"model_a": "bert_base", "model_b": "foodobert_v1",
                                        "diff_point": -0.015, "diff_ci_low": -0.03,
                                        "diff_ci_high": 0.0, "significant": False, "ci": 0.95}],
                    "mcnemar_pairs": [mc("bert_base", "foodobert_v1", 0.08)]},
    }


def _gold_kfold():
    """Shape of reports/phase1_gold_kfold.json. NOTE: json.dump(default=str)
    stringifies the int size keys -> the aggregator must read "100" for 100."""
    def by_size():
        return {
            "100": {"micro_f1": _ms(0.40, 0.03, 10)},   # stringified int keys
            "300": {"micro_f1": _ms(0.55, 0.02, 10)},
            "800": {"micro_f1": _ms(0.62, 0.02, 6)},
        }
    return {"ran": True, "config": {"train_sizes": [100, 300, 800]},
            "results": {mk: {"by_size": by_size()} for mk in MODELS}}


def _cookbert():
    """Shape of reports/phase1_cookbert_suite.json."""
    schemes = ["food-classification", "foodon", "hansard-parent",
               "hansard-closest", "snomedct"]
    pubs = {"food-classification": 94.47, "foodon": 73.42, "hansard-parent": 85.83,
            "hansard-closest": 76.08, "snomedct": 71.87}
    results = {}
    for mk in ("foodobert_v1", "bert_base"):
        results[mk] = {s: {"agg": {"f1": _ms(0.90, 0.01, 10),
                                   "precision": _ms(0.9), "recall": _ms(0.9),
                                   "accuracy": _ms(0.95)}} for s in schemes}
    return {"ran": True, "config": {"schemes": schemes},
            "plan": {"per_scheme": {s: {"cookbert_f1": pubs[s]} for s in schemes}},
            "near_dup": {"n_foodbase": 1000, "n_near_dup": 37, "min_jaccard": 0.5},
            "results": results}


def _probes():
    """Shape of reports/phase1_probes.json."""
    def ci(point):
        return {"point": point, "ci_low": point - 0.03, "ci_high": point + 0.03}
    directions = ["title->instructions", "ingredients->instructions", "title->ingredients"]
    per_model = {}
    for mk, base in zip(MODELS, (0.016, 0.122, 0.064, 0.038)):
        per_model[mk] = {d: {"r@1": base, "r@10": base * 3, "mrr": base,
                             "mrr_ci": ci(base)} for d in directions}
    paired = {d: [{"model_a": "foodobert_v1", "model_b": "cookbert",
                   "diff_point": 0.084, "diff_ci_low": 0.074, "diff_ci_high": 0.095,
                   "significant": True}] for d in directions}
    step = {"n_examples": 5000, "chance": 0.5,
            "per_model": {mk: {"accuracy": 0.55, "accuracy_ci": ci(0.55)} for mk in MODELS}}
    return {"ran": True, "retrieval": {"directions": directions, "n_recipes": 2000,
                                       "n_resamples": 2000, "ci": 0.95,
                                       "per_model": per_model, "paired_mrr": paired},
            "step_order": step}


def _write_all(reports_dir):
    (reports_dir / SRC_WEEK10).write_text(json.dumps(_week10()))
    (reports_dir / SRC_SIGNIFICANCE).write_text(json.dumps(_significance()))
    # gold_kfold written with default=str to reproduce the int->str key quirk
    (reports_dir / SRC_GOLD_KFOLD).write_text(json.dumps(_gold_kfold(), default=str))
    (reports_dir / SRC_COOKBERT).write_text(json.dumps(_cookbert()))
    (reports_dir / SRC_PROBES).write_text(json.dumps(_probes()))


# ──────────────────────────────────────────────────────────────────────────────
# Loading + presence
# ──────────────────────────────────────────────────────────────────────────────

class TestLoadSources:
    def test_all_present(self, tmp_path):
        _write_all(tmp_path)
        src = load_sources(tmp_path)
        assert all(src.present.values())
        assert src.week10 is not None

    def test_none_present(self, tmp_path):
        src = load_sources(tmp_path)
        assert not any(src.present.values())
        assert src.week10 is None

    def test_partial(self, tmp_path):
        (tmp_path / SRC_WEEK10).write_text(json.dumps(_week10()))
        src = load_sources(tmp_path)
        assert src.present[SRC_WEEK10] is True
        assert src.present[SRC_PROBES] is False

    def test_corrupt_json_is_absent_not_crash(self, tmp_path):
        (tmp_path / SRC_WEEK10).write_text("{not valid json")
        src = load_sources(tmp_path)
        assert src.present[SRC_WEEK10] is False  # treated as missing, no raise

    def test_plan_only_jsons_treated_as_absent(self, tmp_path):
        # The Phase-1 runners also write a JSON in dry-run/plan mode (no
        # results); those must NOT count as a completed run.
        (tmp_path / SRC_WEEK10).write_text(json.dumps({"ran": False, "aggregated": None}))
        (tmp_path / SRC_SIGNIFICANCE).write_text(
            json.dumps({"ci": 0.95, "ner": None, "cuisine": None}))
        (tmp_path / SRC_GOLD_KFOLD).write_text(
            json.dumps({"ran": False, "results": None, "config": {"train_sizes": [100]}}))
        (tmp_path / SRC_COOKBERT).write_text(json.dumps({"ran": False, "results": None}))
        (tmp_path / SRC_PROBES).write_text(
            json.dumps({"ran": False, "retrieval": None, "step_order": None}))
        src = load_sources(tmp_path)
        assert not any(src.present.values()), "plan-only stubs must count as absent"
        md = build_report(src)
        assert "PARTIAL — 0/5" in md

    def test_real_results_still_present_alongside_plan_fields(self, tmp_path):
        # A real week10 payload has ran=True + aggregated; must be present.
        (tmp_path / SRC_WEEK10).write_text(json.dumps(_week10()))
        src = load_sources(tmp_path)
        assert src.present[SRC_WEEK10] is True


# ──────────────────────────────────────────────────────────────────────────────
# Full report
# ──────────────────────────────────────────────────────────────────────────────

class TestFullReport:
    def test_renders_all_sections(self, tmp_path):
        _write_all(tmp_path)
        md = build_report(load_sources(tmp_path))
        for header in ("## NER", "## Few-shot gold-NER", "## FoodBase NER",
                       "## Cross-view retrieval", "## Step-order probe",
                       "## MLM perplexity", "## Cuisine classification"):
            assert header in md
        assert "pending" not in md.lower()

    def test_ner_numbers_present(self, tmp_path):
        _write_all(tmp_path)
        md = build_report(load_sources(tmp_path))
        assert "0.6180" in md  # bert_base micro F1 mean
        assert "0.6127" in md  # foodobert_v1 micro F1 mean

    def test_few_shot_reads_stringified_int_keys(self, tmp_path):
        # The critical quirk: size keys are "100"/"300"/"800" in the JSON.
        _write_all(tmp_path)
        md = build_report(load_sources(tmp_path))
        assert "size 100" in md and "size 800" in md
        assert "0.4000" in md  # size-100 micro mean rendered
        assert "0.6200" in md  # size-800 micro mean rendered

    def test_foodbase_targets_and_pct(self, tmp_path):
        _write_all(tmp_path)
        md = build_report(load_sources(tmp_path))
        assert "94.47" in md       # CookBERT published target
        assert "90.0000" in md      # our F1 rendered as a percentage (0.90 -> 90)

    def test_retrieval_paired_significance_star(self, tmp_path):
        _write_all(tmp_path)
        md = build_report(load_sources(tmp_path))
        assert "title->instructions" in md
        assert "*" in md  # significant paired MRR difference marked

    def test_mlm_and_cuisine(self, tmp_path):
        _write_all(tmp_path)
        md = build_report(load_sources(tmp_path))
        assert "346.15" in md       # bert_base perplexity
        assert "McNemar" in md       # cuisine McNemar row present

    def test_caveats_section(self, tmp_path):
        _write_all(tmp_path)
        md = build_report(load_sources(tmp_path))
        assert "Mereddy" in md       # the excluded-benchmark caveat
        assert "weak" in md.lower()


# ──────────────────────────────────────────────────────────────────────────────
# Partial / degraded reports
# ──────────────────────────────────────────────────────────────────────────────

class TestPartialReport:
    def test_empty_sources_no_crash_all_pending(self, tmp_path):
        md = build_report(load_sources(tmp_path))
        assert "PARTIAL" in md
        # every section should say pending for its source
        assert md.lower().count("pending") >= 5

    def test_only_week10_present(self, tmp_path):
        (tmp_path / SRC_WEEK10).write_text(json.dumps(_week10()))
        md = build_report(load_sources(tmp_path))
        # NER/MLM/cuisine (week10-backed) render numbers; probes/foodbase pending
        assert "0.6180" in md
        assert "pending" in md.lower()
        assert "⏳ missing" in md

    def test_only_probes_present(self, tmp_path):
        (tmp_path / SRC_PROBES).write_text(json.dumps(_probes()))
        md = build_report(load_sources(tmp_path))
        assert "title->instructions" in md
        # NER section pending (no week10)
        assert "## NER" in md
        assert "pending" in md.lower()

    def test_significance_missing_shows_pending_pairs(self, tmp_path):
        # week10 present (NER table renders) but significance absent (no CIs).
        (tmp_path / SRC_WEEK10).write_text(json.dumps(_week10()))
        md = build_report(load_sources(tmp_path))
        assert "0.6180" in md
        assert "Paired micro-F1 differences" in md
        # the paired block should be pending since significance is missing
        idx = md.find("Paired micro-F1 differences")
        assert "pending" in md[idx:idx + 400].lower()

    def test_model_order_preserved(self, tmp_path):
        _write_all(tmp_path)
        md = build_report(load_sources(tmp_path), model_order=["foodobert_v1", "bert_base"])
        # foodobert should appear before bert in the NER table body
        i_food = md.find("FoodoBERT-v1")
        i_bert = md.find("BERT-base")
        assert i_food < i_bert
