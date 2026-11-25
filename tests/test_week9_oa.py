"""Tests for the Week-9 order-aware FoodoBERT training additions.

Torch-free: span index vs the original regex, unit probabilities / budget control,
ingredient shuffling, Kendall distance, order hard negatives, partial-order pair
classification, config + arm matching.

Torch / tokenizer (skipped if unavailable): the span collator's masking
invariants and GradCache exactness with the extra views.
"""

import gzip
import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pytest

from src.training import order_aware as oa
from src.training.contrastive_pretrain import (
    ContrastiveConfig,
    build_sop_batch,
    check_arms_matched,
    render_mlm_text,
    view_texts,
)
from src.training.span_masking import (
    SalienceSpanIndex,
    build_units,
    unit_probabilities,
)

TABLE = Path("reports/week9_entity_salience_table.json")
VAL = Path("corpus/multiview/val.jsonl.gz")


# ──────────────────────────────────────────────────────────────────────────────
# Fast span index == the original regex
# ──────────────────────────────────────────────────────────────────────────────

class TestSpanIndex:
    def test_basic_longest_match_and_boundaries(self):
        idx = SalienceSpanIndex({"butter": 0.2, "peanut butter": 0.9, "salt": 0.1})
        text = "Add peanut butter and Butter, then salted water; salt."
        got = [(s, e, t) for s, e, t in idx.find_spans(text)]
        terms = [t for _, _, t in got]
        assert terms == ["peanut butter", "butter", "salt"]       # 'salted' must not match 'salt'
        assert text[got[0][0]:got[0][1]].lower() == "peanut butter"

    def test_non_overlapping_and_no_letter_adjacency(self):
        idx = SalienceSpanIndex({"cream": 0.5, "cream cheese": 0.5, "ice": 0.1})
        spans = idx.find_spans("ice cream cheese, icecream, cream.")
        assert [t for *_, t in spans] == ["ice", "cream cheese", "cream"]
        assert all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1))

    def test_terms_starting_with_non_letters(self):
        idx = SalienceSpanIndex({"* mirin": 0.3, "1 cup flour": 0.2, "'nduja": 0.4})
        assert [t for *_, t in idx.find_spans("use * mirin and 1 cup flour, plus 'nduja")] == \
            ["* mirin", "1 cup flour", "'nduja"]

    def test_length_changing_lowercase_keeps_offsets(self):
        # 'İ'.lower() is two characters; offsets must still index the ORIGINAL text.
        idx = SalienceSpanIndex({"salt": 0.1})
        text = "İ salt"
        spans = idx.find_spans(text)
        assert spans and text[spans[0][0]:spans[0][1]] == "salt"

    @pytest.mark.skipif(not (TABLE.exists() and VAL.exists()), reason="needs the salience table + val corpus")
    def test_matches_original_regex_on_real_table_and_docs(self):
        import re

        from src.training.entity_salience import (
            SalienceEntry,
            build_term_pattern,
            find_entity_spans,
        )

        rows = json.loads(TABLE.read_text())["terms"]
        entries = [SalienceEntry(term=r["term"], category=r["category"],
                                 corpus_count=r["corpus_count"], corpus_freq=r["corpus_freq"],
                                 general_freq=r["general_freq"], pmi_score=r["pmi_score"])
                   for r in rows]
        # NOTE: entity_salience.build_term_pattern has an operator-precedence bug
        # (the lookbehind binds only to the first alternative and the lookahead only
        # to the last, so most terms match inside words). Compare to a correctly
        # grouped regex instead; the bug itself is asserted below.
        terms = sorted({e.term for e in entries if e.term}, key=len, reverse=True)
        alt = "|".join(re.escape(t) for t in terms)
        pat = re.compile(rf"(?<![A-Za-z])(?:{alt})(?![A-Za-z])", re.IGNORECASE)
        buggy = build_term_pattern(entries)
        assert [m for m in find_entity_spans("Quick and easy", buggy)] != [], \
            "if this fails the upstream regex was fixed; drop this assertion"
        idx = SalienceSpanIndex({e.term: 0.0 for e in entries})
        n = mismatches = total = 0
        with gzip.open(VAL, "rt") as fh:
            for line in fh:
                rec = json.loads(line)
                text = render_mlm_text(rec)
                a = [(s, e) for s, e, _ in find_entity_spans(text, pat)]
                b = [(s, e) for s, e, _ in idx.find_spans(text)]
                total += len(a)
                if a != b:
                    mismatches += 1
                n += 1
                if n >= 120:
                    break
        assert total > 500, "sanity: the sample should contain many spans"
        assert mismatches == 0, f"{mismatches}/{n} documents differ from the regex"


# ──────────────────────────────────────────────────────────────────────────────
# Unit probabilities + budget control
# ──────────────────────────────────────────────────────────────────────────────

class TestUnitProbabilities:
    def test_budget_is_preserved_when_feasible(self):
        counts = np.array([2, 1, 1, 3, 1, 1, 1, 2, 1, 1])
        is_ent = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=bool)
        sal = np.array([0.9, 0, 0, 0.5, 0, 0, 0, 0, 0, 0])
        p = unit_probabilities(counts, is_ent, sal, base=0.15, p_max=0.5, curriculum=1.0)
        assert float((p * counts).sum()) == pytest.approx(0.15 * counts.sum(), rel=1e-9)
        assert p[0] > p[3] > p[1] > 0           # more salient entity > less > plain word

    def test_curriculum_zero_is_uniform(self):
        counts = np.array([2, 1, 1, 3, 1])
        is_ent = np.array([1, 0, 0, 1, 0], dtype=bool)
        sal = np.array([1.0, 0, 0, 1.0, 0])
        p = unit_probabilities(counts, is_ent, sal, base=0.15, p_max=0.5, curriculum=0.0)
        assert np.allclose(p, 0.15)

    def test_infeasible_entity_mass_is_scaled_down(self):
        counts = np.array([5, 1])
        is_ent = np.array([1, 0], dtype=bool)
        sal = np.array([1.0, 0.0])
        p = unit_probabilities(counts, is_ent, sal, base=0.15, p_max=0.5, curriculum=1.0)
        assert p[1] == 0.0
        assert float((p * counts).sum()) == pytest.approx(0.15 * counts.sum(), rel=1e-9)

    def test_all_entity_document(self):
        counts = np.array([2, 2])
        p = unit_probabilities(counts, np.array([1, 1], dtype=bool), np.array([1.0, 1.0]),
                               base=0.15, p_max=0.5, curriculum=1.0)
        assert float((p * counts).sum()) <= 0.15 * counts.sum() + 1e-9

    def test_empty(self):
        assert unit_probabilities(np.array([]), np.array([], dtype=bool), np.array([]),
                                  base=0.15, p_max=0.5, curriculum=1.0).size == 0


class TestBuildUnits:
    def test_words_and_entity_absorption(self):
        # tokens:  [CLS] pea ##nut but ##ter and [SEP]   (word ids None,0,0,1,1,2,None)
        word_ids = [None, 0, 0, 1, 1, 2, None]
        offsets = np.array([[0, 0], [0, 3], [3, 6], [7, 10], [10, 13], [14, 17], [0, 0]])
        special = np.array([1, 0, 0, 0, 0, 0, 1], dtype=bool)
        # entity "peanut butter" covers chars 0..13 -> words 0 and 1 become ONE unit
        uot, is_ent, sal = build_units(word_ids, offsets, special, [(0, 13, "peanut butter")],
                                       {"peanut butter": 0.7})
        assert uot[0] == -1 and uot[-1] == -1
        assert len({uot[1], uot[2], uot[3], uot[4]}) == 1
        assert uot[5] not in (uot[1],)
        assert is_ent.sum() == 1 and float(sal[uot[1]]) == pytest.approx(0.7)

    def test_no_spans_every_word_is_its_own_unit(self):
        word_ids = [None, 0, 0, 1, None]
        uot, is_ent, _ = build_units(word_ids, np.zeros((5, 2), dtype=np.int64),
                                     np.array([1, 0, 0, 0, 1], dtype=bool), [], {})
        assert uot[1] == uot[2] != uot[3] and not is_ent.any()


# ──────────────────────────────────────────────────────────────────────────────
# Ingredient shuffling, Kendall, hard negatives, partial order
# ──────────────────────────────────────────────────────────────────────────────

REC = {"title": "Pancakes", "ingredients": ["flour", "sugar", "eggs", "milk", "butter"],
       "steps": ["Whisk the flour, sugar and eggs.", "Pour in the milk and stir the batter.",
                 "Meanwhile, melt the butter in a pan.", "Fry the batter until golden.",
                 "Serve it hot."]}


class TestShuffle:
    def test_view_texts_shuffles_only_ingredients_and_is_fresh(self):
        base = view_texts(REC)
        rng = random.Random(1)
        outs = {view_texts(REC, rng)["ingredients"] for _ in range(20)}
        assert len(outs) > 1                                   # fresh permutation each call
        for o in outs:
            assert sorted(o.split(", ")) == sorted(base["ingredients"].split(", "))
        s = view_texts(REC, random.Random(3))
        assert s["title"] == base["title"] and s["instructions"] == base["instructions"]

    def test_default_is_unchanged_p1_behaviour(self):
        assert view_texts(REC) == view_texts(REC, None)
        assert render_mlm_text(REC).startswith("Pancakes Ingredients: flour, sugar, eggs")

    def test_second_view_differs_from_first(self):
        rng = random.Random(0)
        first = oa.shuffled_copy(["a", "b", "c", "d"], rng)
        for _ in range(30):
            assert oa.shuffled_copy(["a", "b", "c", "d"], rng, avoid=first) != first

    def test_short_lists_pass_through(self):
        assert oa.shuffled_copy(["x"], random.Random(0), avoid=["x"]) == ["x"]


class TestKendall:
    def test_known_values(self):
        assert oa.kendall_distance([0, 1, 2, 3]) == 0.0
        assert oa.kendall_distance([3, 2, 1, 0]) == 1.0
        assert oa.kendall_distance([1, 0, 2, 3]) == pytest.approx(1 / 6)

    def test_sampled_permutation_meets_threshold_and_is_a_permutation(self):
        rng = random.Random(0)
        for n in (2, 4, 7, 15):
            for _ in range(50):
                perm = oa.sample_order_permutation(n, rng, 0.5)
                assert sorted(perm) == list(range(n))
                assert oa.kendall_distance(perm) >= 0.5
        assert oa.sample_order_permutation(1, rng, 0.5) is None

    def test_never_a_lone_adjacent_swap(self):
        rng = random.Random(1)
        for _ in range(200):
            perm = oa.sample_order_permutation(6, rng, 0.5)
            assert oa.kendall_distance(perm) > 1 / 15 + 1e-9


class _WordTok:
    """Minimal tokenizer stand-in: one token per whitespace word, truncation honoured."""

    def __call__(self, texts, truncation=False, max_length=None, **_):
        ids = []
        for t in texts:
            toks = t.split()
            if truncation and max_length:
                toks = toks[:max_length]
            ids.append([hash(w) & 0xFFFF for w in toks])
        return {"input_ids": ids}


class TestOrderNegatives:
    def _recs(self, n_steps_list):
        return [{"steps": [f"step{k} item{k} word{k}" for k in range(n)]} for n in n_steps_list]

    def test_validity_rules(self):
        recs = self._recs([2, 3, 4, 8])
        texts, valid = oa.build_order_negatives(recs, random.Random(0), _WordTok(), min_steps=4,
                                                min_kendall=0.5, max_length=500)
        assert valid == [False, False, True, True]
        for r, t, v in zip(recs, texts, valid):
            orig = " ".join(r["steps"])
            assert (t != orig) == v                            # valid -> differs; invalid -> placeholder
            if v:
                assert sorted(t.split()) == sorted(orig.split())   # same words, new order

    def test_truncation_identical_negative_is_rejected_or_repaired(self):
        # max_length 6 words = only the first two steps are visible. A permutation
        # that leaves those unchanged would be an identical (unwinnable) input.
        recs = self._recs([8] * 40)
        tok = _WordTok()
        texts, valid = oa.build_order_negatives(recs, random.Random(2), tok, min_steps=4,
                                                min_kendall=0.5, max_length=6)
        for r, t, v in zip(recs, texts, valid):
            if v:
                assert tok([t], truncation=True, max_length=6)["input_ids"] != \
                    tok([" ".join(r["steps"])], truncation=True, max_length=6)["input_ids"]
        assert sum(valid) >= 38          # the reversal fallback repairs nearly all of them

    def test_deterministic(self):
        recs = self._recs([6, 6, 6])
        a = oa.build_order_negatives(recs, random.Random(5), _WordTok(), min_steps=4,
                                     min_kendall=0.5, max_length=100)
        b = oa.build_order_negatives(recs, random.Random(5), _WordTok(), min_steps=4,
                                     min_kendall=0.5, max_length=100)
        assert a == b


class TestPartialOrder:
    NAMES = ["flour", "sugar", "eggs", "milk", "butter"]

    def test_marker_pair_is_weak(self):
        info = oa.classify_pair("Pour in the milk.", "Meanwhile, melt the butter.", self.NAMES)
        assert info["marker"] and info["weak"] and oa.sop_group(info) == "marker"

    def test_shared_ingredient_is_dependent(self):
        info = oa.classify_pair("Whisk the flour and eggs.", "Add more flour.", self.NAMES)
        assert not info["weak"] and oa.sop_group(info) == "dependent"

    def test_back_reference_makes_dependent_even_without_shared_ingredient(self):
        info = oa.classify_pair("Whisk the flour.", "Pour the batter into a pan.", self.NAMES)
        assert info["backref"] and not info["weak"]

    def test_unrelated_steps_are_weak_not_marker(self):
        info = oa.classify_pair("Whisk the flour.", "Grease a pan with butter.", self.NAMES)
        assert info["weak"] and not info["marker"] and oa.sop_group(info) == "weak"

    def test_classification_is_symmetric(self):
        a, b = "Whisk the flour.", "Grease a pan with butter."
        assert oa.classify_pair(a, b, self.NAMES)["weak"] == oa.classify_pair(b, a, self.NAMES)["weak"]

    def test_soft_targets_in_sop_batch(self):
        recs = [dict(REC, id=i) for i in range(6)]
        batch = build_sop_batch(recs, random.Random(0), 100, soft_independent=True)
        assert batch
        for x in batch:
            if x["group"] in ("marker", "weak"):
                assert x["target"] == 0.5
            else:
                assert x["target"] == float(x["correct"])
        hard = build_sop_batch(recs, random.Random(0), 100, soft_independent=False)
        assert all(x["target"] in (0.0, 1.0) for x in hard)


# ──────────────────────────────────────────────────────────────────────────────
# Config + arm matching
# ──────────────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_defaults_are_p1_behaviour(self):
        c = ContrastiveConfig()
        assert not (c.salience_masking or c.ingredient_shuffle or c.ingredient_invariance
                    or c.order_hard_negatives) and c.sop_weight == 0.0

    def test_new_switches_are_excluded_from_matching(self):
        base = ContrastiveConfig()
        oa_cfg = ContrastiveConfig(salience_masking=True, ingredient_shuffle=True,
                                   ingredient_invariance=True, order_hard_negatives=True,
                                   sop_weight=0.3, init_from="x", output_dir="y", name="z")
        assert check_arms_matched([base, oa_cfg])["matched"]

    def test_other_fields_still_compared(self):
        assert not check_arms_matched([ContrastiveConfig(), ContrastiveConfig(max_steps=7)])["matched"]
        assert not check_arms_matched([ContrastiveConfig(),
                                       ContrastiveConfig(salience_table="other.json")])["matched"]

    @pytest.mark.parametrize("kw, msg", [
        (dict(hn_min_kendall=1.5), "hn_min_kendall"),
        (dict(hn_min_steps=1), "hn_min_steps"),
        (dict(curriculum_fraction=0.0), "curriculum_fraction"),
        (dict(entity_mlm_probability_max=0.05), "entity_mlm_probability_max"),
        (dict(sop_weight=-1), "sop_weight"),
        (dict(order_hard_negatives=True, contrastive_weight=0.0), "need contrastive_weight"),
        (dict(salience_masking=True, mlm_weight=0.0, contrastive_weight=1.0), "salience_masking"),
    ])
    def test_validation(self, kw, msg):
        with pytest.raises(ValueError, match=msg):
            ContrastiveConfig(**kw).validate()


# ──────────────────────────────────────────────────────────────────────────────
# Torch + tokenizer
# ──────────────────────────────────────────────────────────────────────────────

def _tok():
    pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    try:
        return tf.AutoTokenizer.from_pretrained("bert-base-uncased")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer unavailable: {e}")


class TestSalienceCollator:
    TEXT = ("Pancakes Ingredients: peanut butter, brown sugar, eggs Instructions: Whisk the "
            "peanut butter and brown sugar until smooth, then fold in the eggs and bake.")

    def _collator(self, **kw):
        from src.training.span_masking import SalienceSpanCollator

        tok = _tok()
        idx = SalienceSpanIndex({"peanut butter": 0.9, "brown sugar": 0.8, "eggs": 0.2, "bake": 0.7})
        return tok, SalienceSpanCollator(tok, idx, max_length=64, seed=0, **kw)

    def test_whole_unit_consistency(self):
        tok, col = self._collator()
        col.curriculum = 1.0
        enc = tok([self.TEXT], return_offsets_mapping=True)
        wid = enc.word_ids(0)
        spans = col.index.find_spans(self.TEXT)
        for trial in range(40):
            col.rng = np.random.default_rng(trial)
            b = col([self.TEXT])
            masked = (b["labels"][0] != -100).numpy()
            by_word: dict[int, set] = {}
            for t, w in enumerate(wid):
                if w is not None:
                    by_word.setdefault(w, set()).add(bool(masked[t]))
            assert all(len(v) == 1 for v in by_word.values()), "a word was partly masked"
            off = enc["offset_mapping"][0]
            for (s, e, _) in spans:
                inside = {bool(masked[t]) for t, (a, _) in enumerate(off)
                          if wid[t] is not None and s <= a < e}
                assert len(inside) <= 1, "an entity span was partly masked"

    def test_special_tokens_never_masked_and_labels_hold_originals(self):
        tok, col = self._collator()
        col.curriculum = 1.0
        enc = tok([self.TEXT], truncation=True, max_length=64)
        b = col([self.TEXT])
        lab, ids = b["labels"][0], np.array(enc["input_ids"][0])
        assert lab[0] == -100 and lab[len(ids) - 1] == -100
        m = lab != -100
        assert (lab[m].numpy() == ids[m.numpy()]).all()

    def test_replacement_split_is_80_10_10(self):
        tok, col = self._collator(base_prob=0.3, max_prob=0.5)
        col.curriculum = 0.0
        enc = tok([self.TEXT], truncation=True, max_length=64)
        ids = np.array(enc["input_ids"][0])
        n = mask = keep = 0
        for trial in range(300):
            col.rng = np.random.default_rng(trial)
            b = col([self.TEXT])
            m = (b["labels"][0] != -100).numpy()
            out = b["input_ids"][0].numpy()
            n += m.sum()
            mask += (out[m] == tok.mask_token_id).sum()
            keep += (out[m] == ids[m]).sum()
        assert 0.74 < mask / n < 0.86
        assert 0.06 < keep / n < 0.14
        assert 0.06 < (n - mask - keep) / n < 0.14

    def test_overall_mask_rate_stays_at_budget_with_and_without_curriculum(self):
        tok, col = self._collator()
        for c in (0.0, 1.0):
            col.curriculum = c
            col.stats()
            for trial in range(150):
                col.rng = np.random.default_rng(trial)
                col([self.TEXT])
            st = col.stats()
            assert abs(st["mask_rate"] - 0.15) < 0.035, (c, st)

    def test_curriculum_shifts_masking_toward_high_salience_entities(self):
        tok, col = self._collator()
        rates = {}
        for c in (0.0, 1.0):
            col.curriculum = c
            col.stats()
            for trial in range(200):
                col.rng = np.random.default_rng(1000 + trial)
                col([self.TEXT])
            rates[c] = col.stats()["entity_mask_rate"]
        assert rates[1.0] > rates[0.0] + 0.05

    def test_batch_is_never_all_unmasked(self):
        tok, col = self._collator(base_prob=0.0, max_prob=0.0)
        col.base = 0.0
        b = col(["a b"])
        assert (b["labels"] != -100).any()


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="needs torch")
class TestGradCacheWithExtraViews:
    def _model(self):
        import transformers as tf

        tok = _tok()
        cfg = tf.BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=2,
                            num_attention_heads=2, intermediate_size=64,
                            hidden_dropout_prob=0.2, attention_probs_dropout_prob=0.2)
        import torch

        torch.manual_seed(0)
        return tok, tf.BertForMaskedLM(cfg)

    def test_order_aware_gradcache_equals_direct_backward(self):
        import contextlib

        import torch

        from src.training.contrastive_pretrain import (
            _encode,
            _view_len,
            grad_cache_contrastive_step,
            order_aware_info_nce,
        )

        tok, model = self._model()
        cfg = ContrastiveConfig(contrastive_batch_size=8, contrastive_chunk=2, temperature=0.1,
                                view_max_length={"title": 16, "ingredients": 16, "instructions": 24},
                                ingredient_invariance=True, order_hard_negatives=True)
        n = 8
        views = {
            "title": [f"recipe number {i} soup" for i in range(n)],
            "ingredients": [f"onion, carrot, salt {i}" for i in range(n)],
            "instructions": [f"chop the onion then boil for {i} minutes and serve hot" for i in range(n)],
            "ingredients2": [f"salt {i}, carrot, onion" for i in range(n)],
            "instr_neg": [f"serve hot and boil for {i} minutes then chop the onion" for i in range(n)],
        }
        hn_valid = [True, True, False, True, True, False, True, True]
        model.train()
        enc = model.base_model
        dev = torch.device("cpu")

        torch.manual_seed(321)
        model.zero_grad()
        embs = {v: torch.cat([_encode(enc, tok, views[v][s:s + 2], _view_len(cfg, v), dev,
                                      contextlib.nullcontext) for s in range(0, n, 2)])
                for v in views}
        core = {k: v for k, v in embs.items() if k != "instr_neg"}
        loss = order_aware_info_nce(core, temperature=0.1, hn_emb=embs["instr_neg"],
                                    hn_valid=torch.tensor(hn_valid), invariance=True)
        loss.backward()
        direct = {k: p.grad.clone() for k, p in enc.named_parameters() if p.grad is not None}

        torch.manual_seed(321)
        model.zero_grad()
        gc_loss = grad_cache_contrastive_step(enc, tok, views, cfg, dev, contextlib.nullcontext,
                                              weight=1.0, hn_valid=hn_valid)
        cached = {k: p.grad.clone() for k, p in enc.named_parameters() if p.grad is not None}
        assert gc_loss == pytest.approx(float(loss.detach()), rel=1e-5)
        assert set(cached) == set(direct)
        for k in direct:
            assert torch.allclose(cached[k], direct[k], atol=1e-6, rtol=1e-4), k

    def test_reduces_to_multiview_when_switches_off(self):
        import torch

        from src.training.contrastive_pretrain import multiview_info_nce, order_aware_info_nce

        torch.manual_seed(0)
        emb = {v: torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
               for v in ("title", "ingredients", "instructions")}
        a = multiview_info_nce(emb, temperature=0.1, fn_pairs=[(0, 1), (1, 0)])
        b = order_aware_info_nce(emb, temperature=0.1, fn_pairs=[(0, 1), (1, 0)])
        assert float(a) == pytest.approx(float(b), rel=1e-6)

    def test_hard_negative_that_beats_the_positive_raises_loss_and_invalid_is_ignored(self):
        import torch

        from src.training.contrastive_pretrain import order_aware_info_nce

        torch.manual_seed(0)
        emb = {v: torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
               for v in ("title", "ingredients", "instructions")}
        base = order_aware_info_nce(emb, temperature=0.1)
        # negative identical to the positive instructions -> an unwinnable column, loss up
        up = order_aware_info_nce(emb, temperature=0.1, hn_emb=emb["instructions"].clone(),
                                  hn_valid=torch.ones(4, dtype=torch.bool))
        assert float(up) > float(base)
        # the same column marked invalid must leave the loss unchanged
        same = order_aware_info_nce(emb, temperature=0.1, hn_emb=emb["instructions"].clone(),
                                    hn_valid=torch.zeros(4, dtype=torch.bool))
        assert float(same) == pytest.approx(float(base), rel=1e-6)
        assert torch.isfinite(same)
