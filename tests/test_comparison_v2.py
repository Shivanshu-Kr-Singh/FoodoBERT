"""Tests for the comparison-v2 assembler."""
import json

from src.evaluation import comparison_report as cr
from src.evaluation.comparison_v2 import (
    _pair_from_probes,
    build_report_v2,
    load_sources_v2,
)

DIRS = ["title->instructions", "ingredients->instructions", "title->ingredients"]


def _probe(models, pairs):
    ci = lambda p: {"point": p, "ci_low": p - .01, "ci_high": p + .01}  # noqa: E731
    per = {m: {d: {"r@1": .1, "r@10": .3, "mrr": .2, "mrr_ci": ci(.2)} for d in DIRS} for m in models}
    return {"ran": True, "retrieval": {"directions": DIRS, "n_recipes": 2000, "per_model": per,
                                       "paired_mrr": {d: pairs for d in DIRS}, "ci": .95, "n_resamples": 10},
            "step_order": {"n_examples": 10, "chance": .5, "per_model": {
                m: {"accuracy": .6, "accuracy_ci": ci(.6)} for m in models}}}


def _pair(a, b, d, lo, hi):
    return {"model_a": a, "model_b": b, "diff_point": d, "diff_ci_low": lo, "diff_ci_high": hi,
            "significant": lo > 0 or hi < 0}


class TestPairSign:
    def test_same_direction(self):
        pr = _probe(["x", "y"], [_pair("x", "y", .5, .4, .6)])
        assert _pair_from_probes(pr, DIRS[0], "x", "y") == (.5, .4, .6)

    def test_reversed_direction_flips_sign_and_swaps_bounds(self):
        pr = _probe(["x", "y"], [_pair("x", "y", .5, .4, .6)])
        d, lo, hi = _pair_from_probes(pr, DIRS[0], "y", "x")
        assert (d, lo, hi) == (-.5, -.6, -.4)

    def test_missing_pair(self):
        pr = _probe(["x", "y"], [])
        assert _pair_from_probes(pr, DIRS[0], "x", "y") is None


class TestReport:
    def _write(self, tmp, models, pairs, kfold=None):
        (tmp / "week10_model_comparison.json").write_text(json.dumps({"ran": True, "aggregated": {
            "bert_base": {"ner_micro_f1": {"mean": .6, "std": 0, "n": 3},
                          "mlm": {"perplexity": 346, "eval_loss": 5.8, "top1_accuracy": .17}}}}))
        (tmp / "phase3_probes.json").write_text(json.dumps(_probe(models, pairs)))
        (tmp / "phase3_mlm.json").write_text(json.dumps({"results": [
            {"model_key": "foodobert_p1_contrastive", "perplexity": 2.8, "eval_loss": 1.0,
             "top1_accuracy": .74}]}))
        if kfold:
            (tmp / "phase3_gold_kfold.json").write_text(json.dumps(kfold, default=str))

    def test_contrast_rows_and_new_labels(self, tmp_path):
        models = ["foodobert_p1_contrastive", "foodobert_p1_mlm_control"]
        self._write(tmp_path, models, [_pair(models[1], models[0], -.56, -.58, -.54)])
        md = build_report_v2(load_sources_v2(tmp_path))
        assert "P1: contrastive vs its MLM-only control" in md
        assert "+0.5600 [+0.5400, +0.5800]*" in md           # flipped to A - B
        assert "FoodoBERT-v1 + MLM + contrastive (P1)" in md  # Phase-3 label resolved
        assert "2.8" in md                                    # merged MLM row

    def test_missing_checkpoint_is_pending_not_crash(self, tmp_path):
        models = ["foodobert_p1_contrastive", "foodobert_p1_mlm_control"]
        self._write(tmp_path, models, [])
        md = build_report_v2(load_sources_v2(tmp_path))
        assert "P2: grounding+swap vs its MLM-only control** — _pending" in md
        assert "frozen-encoder grounding" in md.lower() and "pending" in md.lower()

    def test_grounding_section_renders_when_provided(self, tmp_path):
        models = ["foodobert_p1_contrastive", "foodobert_p1_mlm_control"]
        self._write(tmp_path, models, [])
        ci = lambda p: {"point": p, "ci_low": p - .02, "ci_high": p + .02}  # noqa: E731
        g = {"n_ground": 100, "n_swap": 90, "per_model": {
            "foodobert_p1_mlm_control": {"ground": ci(.8), "swap": ci(.6)}}}
        md = build_report_v2(load_sources_v2(tmp_path), grounding=g)
        assert "0.8000 [0.7800, 0.8200]" in md

    def test_kfold_stringified_keys_and_merge(self, tmp_path):
        models = ["foodobert_p1_contrastive"]
        kf = {"config": {"train_sizes": [100, 300, 800]}, "results": {
            "foodobert_p1_contrastive": {"by_size": {
                100: {"micro_f1": {"mean": .68, "std": .02, "n": 10}},
                300: {"micro_f1": {"mean": .92, "std": .01, "n": 10}},
                800: {"micro_f1": {"mean": .96, "std": .01, "n": 6}}}}}}
        self._write(tmp_path, models, [], kfold=kf)
        md = build_report_v2(load_sources_v2(tmp_path))
        assert "0.6800 ± 0.0200" in md

    def test_v1_models_unchanged_labels(self):
        assert cr.DEFAULT_MODEL_ORDER == ["bert_base", "foodobert_v1", "recipebert", "cookbert"]


def test_multiple_kfold_and_mlm_files_merge(tmp_path):
    ci = {"mean": .9, "std": .01, "n": 4}
    mk = lambda m: {m: {"by_size": {"100": {"micro_f1": ci}}}}  # noqa: E731
    (tmp_path / "week10_model_comparison.json").write_text(json.dumps(
        {"ran": True, "aggregated": {"bert_base": {"ner_micro_f1": ci}}}))
    (tmp_path / "phase3_gold_kfold.json").write_text(json.dumps(
        {"config": {"train_sizes": [100]}, "results": mk("foodobert_p1_contrastive")}))
    (tmp_path / "phase3_gold_kfold_p2.json").write_text(json.dumps(
        {"config": {"train_sizes": [100]}, "results": mk("foodobert_p2_grounding")}))
    (tmp_path / "phase3_mlm.json").write_text(json.dumps({"results": [
        {"model_key": "foodobert_p1_contrastive", "perplexity": 2.8}]}))
    (tmp_path / "phase3_mlm_p2.json").write_text(json.dumps({"results": [
        {"model_key": "foodobert_p2_grounding", "perplexity": 2.9}]}))
    src = load_sources_v2(tmp_path)
    assert set(src.gold_kfold["results"]) == {"foodobert_p1_contrastive", "foodobert_p2_grounding"}
    agg = src.week10["aggregated"]
    assert agg["foodobert_p1_contrastive"]["mlm"]["perplexity"] == 2.8
    assert agg["foodobert_p2_grounding"]["mlm"]["perplexity"] == 2.9


def test_grounding_pairs_flip_and_render(tmp_path):
    models = ["foodobert_p2_grounding", "foodobert_p1_mlm_control"]
    (tmp_path / "week10_model_comparison.json").write_text(json.dumps(
        {"ran": True, "aggregated": {"bert_base": {"ner_micro_f1": {"mean": .6, "std": 0, "n": 3}}}}))
    (tmp_path / "phase3_probes.json").write_text(json.dumps(_probe(models, [])))
    ci = lambda p: {"point": p, "ci_low": p - .01, "ci_high": p + .01}  # noqa: E731
    g = {"n_ground": 5, "n_swap": 5,
         "per_model": {m: {"ground": ci(.8), "swap": ci(.7)} for m in models},
         "paired_auc": {"ground": [{"model_a": models[1], "model_b": models[0],
                                    "diff_point": -.05, "diff_ci_low": -.06, "diff_ci_high": -.04}],
                        "swap": []}}
    md = build_report_v2(load_sources_v2(tmp_path), grounding=g)
    assert "frozen-probe grounding AUC | +0.0500 [+0.0400, +0.0600]*" in md
