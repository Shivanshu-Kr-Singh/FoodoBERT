"""Tests for the Week-5 tokenization / culinary-vocabulary analysis.

The BERT tokenizer is loaded once (session-scoped, offline) and reused. These
tests pin the behaviour that downstream weeks depend on: fragmentation counts,
entity categorization precedence, vocabulary assembly, and the mean-subword
expansion recipe.
"""

import os

import numpy as np
import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.tokenization import culinary_vocab as cv
from src.tokenization import expansion as exp
from src.tokenization import fragmentation as frag


@pytest.fixture(scope="session")
def tokenizer():
    from src.corpus.builder import load_bert_tokenizer
    return load_bert_tokenizer()


# ──────────────────────────────────────────────────────────────────────────────
# Fragmentation
# ──────────────────────────────────────────────────────────────────────────────

class TestFragmentation:
    def test_single_token_word(self, tokenizer):
        assert frag.fragmentation_of(tokenizer, "salt") == 1

    def test_known_multiword_fragments(self, tokenizer):
        # "garam masala" is a classic multi-piece culinary term.
        assert frag.fragmentation_of(tokenizer, "garam masala") >= 3

    def test_empty_term_is_zero(self, tokenizer):
        assert frag.fragmentation_of(tokenizer, "") == 0
        assert frag.fragmentation_of(tokenizer, "   ") == 0

    def test_probe_set_more_fragmented_than_english(self, tokenizer):
        probe = frag.summarize(
            "probe", frag.analyze_terms(tokenizer, frag.PROBE_TERMS)
        )
        english = frag.summarize(
            "eng", frag.analyze_terms(tokenizer, frag.ENGLISH_BASELINE_TERMS)
        )
        assert probe.avg_fragmentation > english.avg_fragmentation
        assert english.pct_in_vocab > 50.0

    def test_weighted_average_uses_counts(self, tokenizer):
        # Two terms: a frequent 1-piece and a rare 3-piece. The weighted avg
        # must lean toward the frequent term.
        recs = frag.analyze_terms(
            tokenizer,
            ["salt", "garam masala"],
            counts={"salt": 1000, "garam masala": 1},
        )
        rep = frag.summarize("w", recs)
        assert rep.weighted_avg_fragmentation is not None
        assert rep.weighted_avg_fragmentation < rep.avg_fragmentation

    def test_report_fields(self, tokenizer):
        rep = frag.summarize(
            "x", frag.analyze_terms(tokenizer, ["salt", "sugar", "tandoori"])
        )
        d = rep.to_dict()
        for key in ("avg_fragmentation", "histogram", "pct_in_vocab", "worst"):
            assert key in d


# ──────────────────────────────────────────────────────────────────────────────
# Categorization
# ──────────────────────────────────────────────────────────────────────────────

class TestCategorization:
    def test_state_wins_over_process_for_adjectives(self):
        # "chopped" inflects to the verb "chop" but as a surface token it is a
        # preparation STATE — STATE must win.
        assert cv.categorize_term("chopped") == cv.STATE
        assert cv.categorize_term("minced") == cv.STATE
        assert cv.categorize_term("melted") == cv.STATE

    def test_process_verbs(self):
        assert cv.categorize_term("sauté") == cv.PROCESS
        assert cv.categorize_term("bake") == cv.PROCESS

    def test_utensil(self):
        assert cv.categorize_term("pan") == cv.UTENSIL
        assert cv.categorize_term("whisk") == cv.PROCESS  # verb beats utensil

    def test_cuisine(self):
        assert cv.categorize_term("italian") == cv.CUISINE
        assert cv.categorize_term("indian") == cv.CUISINE

    def test_unknown_is_food_term(self):
        assert cv.categorize_term("zzzznotathing") == cv.FOOD_TERM

    def test_empty_is_food_term(self):
        assert cv.categorize_term("") == cv.FOOD_TERM


# ──────────────────────────────────────────────────────────────────────────────
# Vocabulary assembly
# ──────────────────────────────────────────────────────────────────────────────

class TestVocabularyAssembly:
    pytestmark = pytest.mark.requires_local_data
    def test_build_from_real_artifacts(self):
        entries = cv.build_culinary_vocabulary()
        assert len(entries) > 80_000  # dominated by the ingredient vocabulary
        cats = {e.category for e in entries}
        assert cv.INGREDIENT in cats
        assert cv.PROCESS in cats
        assert cv.STATE in cats
        assert cv.UTENSIL in cats
        assert cv.CUISINE in cats

    def test_entries_ranked_by_frequency_within_ingredient(self):
        entries = cv.build_culinary_vocabulary()
        ing = [e for e in entries if e.category == cv.INGREDIENT]
        # top ingredient should be the most frequent one.
        assert ing[0].corpus_count >= ing[10].corpus_count
        assert ing[0].term == "salt"

    def test_category_summary_totals(self):
        entries = cv.build_culinary_vocabulary()
        s = cv.category_summary(entries)
        assert s["total_terms"] == len(entries)
        assert s["n_terms_by_category"][cv.INGREDIENT] > 1000

    def test_unknown_excluded(self):
        entries = cv.build_culinary_vocabulary()
        assert all(e.term != "UNKNOWN" for e in entries)


# ──────────────────────────────────────────────────────────────────────────────
# Expansion experiment
# ──────────────────────────────────────────────────────────────────────────────

class TestExpansion:
    pytestmark = pytest.mark.requires_local_data
    def test_candidates_sorted_by_value_score(self, tokenizer):
        entries = cv.build_culinary_vocabulary()
        cands = exp.select_expansion_candidates(
            tokenizer, entries, top_k=100, min_pieces=2, min_corpus_count=50
        )
        assert len(cands) == 100
        scores = [c.value_score for c in cands]
        assert scores == sorted(scores, reverse=True)

    def test_value_score_definition(self, tokenizer):
        entries = cv.build_culinary_vocabulary()
        cands = exp.select_expansion_candidates(
            tokenizer, entries, top_k=20, min_pieces=2, min_corpus_count=50
        )
        for c in cands:
            assert c.value_score == c.corpus_count * (c.n_pieces - 1)
            assert c.n_pieces >= 2  # single-token terms are excluded

    def test_mean_subword_init(self, tokenizer):
        entries = cv.build_culinary_vocabulary()
        cands = exp.select_expansion_candidates(
            tokenizer, entries, top_k=5, min_pieces=2, min_corpus_count=50
        )
        max_id = max(max(c.piece_ids) for c in cands)
        rng = np.random.RandomState(0)
        emb = rng.randn(max_id + 1, 16).astype("float32")
        vecs = exp.mean_subword_init(cands, emb)
        assert vecs.shape == (len(cands), 16)
        # Each row equals the mean of its piece embeddings.
        for i, c in enumerate(cands):
            assert np.allclose(vecs[i], emb[c.piece_ids].mean(axis=0))

    def test_save_expansion_writes_manifest(self, tokenizer, tmp_path):
        entries = cv.build_culinary_vocabulary()
        cands = exp.select_expansion_candidates(
            tokenizer, entries, top_k=10, min_pieces=2, min_corpus_count=50
        )
        result = exp.save_expansion(cands, out_dir=tmp_path / "exp")
        import json
        manifest = json.loads((tmp_path / "exp" / "added_tokens.json").read_text())
        assert manifest["init_method"] == "mean_subword"
        assert manifest["n_added_tokens"] == 10
        assert len(manifest["tokens"]) == 10
        assert result["summary"]["n_added_tokens"] == 10

    def test_expansion_summary_empty(self):
        s = exp.expansion_summary([])
        assert s["n_added_tokens"] == 0
        assert s["total_tokens_saved"] == 0
