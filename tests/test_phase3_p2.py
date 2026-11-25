"""Tests for Phase-3 / P2 (ingredient-to-step grounding + replaced-ingredient detection).

Torch-free: name cleaning, mention matching, the two example builders and the
invariants the design depends on (mentions masked in grounding; swaps drawn from
the recipe's own list and never duplicating another mention), config matching.

Torch (skipped without torch / the cached tokenizer): token-span bookkeeping,
span pooling, collation, and a tiny-model check that the heads can learn.
"""

import random

import pytest

from src.training import grounding as grd
from src.training.contrastive_pretrain import ContrastiveConfig, check_arms_matched

REC = {
    "ingredients": ["Flour", "sugar", "butter", "eggs", "vanilla extract", "salt"],
    "steps": [
        "Preheat the oven to 350 degrees.",
        "Cream the butter and sugar until fluffy, then beat in the eggs.",
        "Stir in the flour and salt.",
    ],
}


# ──────────────────────────────────────────────────────────────────────────────
# Names + mentions
# ──────────────────────────────────────────────────────────────────────────────

class TestNames:
    def test_clean_names(self):
        out = grd.clean_names(["  Brown   Sugar ", "brown sugar", None, float("nan"), "ab", 7])
        assert out == ["brown sugar"]  # dup/short/NaN dropped; 7 -> "7" too short

    def test_clean_names_keeps_order(self):
        assert grd.clean_names(["Salt", "Pepper", "Basil"]) == ["salt", "pepper", "basil"]


class TestMentions:
    def test_basic(self):
        names = grd.clean_names(REC["ingredients"])
        ms = grd.find_mentions(REC["steps"][1], names)
        found = {names[i] for _, _, i in ms}
        assert found == {"butter", "sugar", "eggs"}

    def test_word_boundary(self):
        # "salted" must not match "salt"
        names = ["salt", "pepper"]
        assert grd.find_mentions("Use salted water.", names) == []

    def test_plural_suffix(self):
        names = ["egg"]
        ms = grd.find_mentions("Beat the eggs well.", names)
        assert len(ms) == 1 and ms[0][2] == 0

    def test_longest_surface_wins(self):
        names = ["vanilla extract", "vanilla"]
        ms = grd.find_mentions("Add vanilla extract.", names)
        assert len(ms) == 1 and names[ms[0][2]] == "vanilla extract"

    def test_head_word_alias_only_when_enabled_and_unique(self):
        names = ["brown sugar", "red onion"]
        assert grd.find_mentions("Add the sugar.", names, allow_alias=False) == []
        ms = grd.find_mentions("Add the sugar.", names, allow_alias=True)
        assert len(ms) == 1 and names[ms[0][2]] == "brown sugar"
        # ambiguous head word -> no alias
        assert grd.find_mentions("Add the sugar.", ["brown sugar", "white sugar"]) == []

    def test_non_overlapping(self):
        ms = grd.find_mentions("Mix flour flour.", ["flour"])
        spans = [(s, e) for s, e, _ in ms]
        assert all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1))


# ──────────────────────────────────────────────────────────────────────────────
# Example builders
# ──────────────────────────────────────────────────────────────────────────────

def _text(ex):
    return "".join(t for t, _ in ex["pieces"])


class TestGroundExample:
    def test_mentions_are_masked_and_labels_match(self):
        for seed in range(20):
            ex = grd.build_example(REC, random.Random(seed), "ground")
            assert ex is not None
            text = _text(ex)
            assert "[MASK]" in text
            # No list ingredient that is labelled positive may still appear in the step.
            for name, y in zip(ex["ingredients"], ex["ing_labels"]):
                if y:
                    assert name not in text.lower(), (name, text)
            assert sum(ex["ing_labels"]) >= 1
            assert len(ex["ingredients"]) == len(ex["ing_labels"])

    def test_positive_ingredients_always_kept_in_list(self):
        big = {"ingredients": [f"ingredient{i:02d}" for i in range(40)] + ["butter", "sugar"],
               "steps": ["Cream the butter and sugar."]}
        for seed in range(10):
            ex = grd.build_example(big, random.Random(seed), "ground")
            assert len(ex["ingredients"]) <= grd.MAX_LIST
            assert {"butter", "sugar"} <= set(ex["ingredients"])
            assert sum(ex["ing_labels"]) == 2

    def test_none_when_no_mentions(self):
        rec = {"ingredients": ["flour", "sugar", "butter"], "steps": ["Preheat the oven."]}
        assert grd.build_example(rec, random.Random(0), "ground") is None

    def test_none_when_too_few_ingredients(self):
        rec = {"ingredients": ["flour", "sugar"], "steps": ["Mix flour and sugar."]}
        assert grd.build_example(rec, random.Random(0), "ground") is None

    def test_bad_kind(self):
        with pytest.raises(ValueError):
            grd.build_example(REC, random.Random(0), "nope")


class TestSwapExample:
    def test_swaps_are_in_list_and_not_duplicating(self):
        n_swapped = 0
        for seed in range(200):
            ex = grd.build_example(REC, random.Random(seed), "swap", p_swap=1.0)
            if ex is None:
                continue
            assert len(ex["mention_labels"]) >= 1
            if ex["swapped"] is not None:
                n_swapped += 1
                assert ex["swapped"] in ex["ingredients"]          # in-list only
                assert sum(ex["mention_labels"]) == 1
                surfaces = [t.lower() for t, is_m in ex["pieces"] if is_m]
                assert len(surfaces) == len(set(surfaces))          # no "flour and flour"
        assert n_swapped > 100

    def test_no_swap_when_p_zero(self):
        for seed in range(30):
            ex = grd.build_example(REC, random.Random(seed), "swap", p_swap=0.0)
            if ex is not None:
                assert ex["swapped"] is None and sum(ex["mention_labels"]) == 0

    def test_swap_rate_matches_p_swap(self):
        n = k = 0
        for seed in range(600):
            ex = grd.build_example(REC, random.Random(seed), "swap", p_swap=0.5)
            if ex is not None:
                n += 1
                k += int(ex["swapped"] is not None)
        assert 0.40 < k / n < 0.60

    def test_swap_uses_exact_names_only(self):
        # head-word aliases are disabled for swap examples
        rec = {"ingredients": ["brown sugar", "unsalted butter", "large eggs"],
               "steps": ["Cream the butter and sugar."]}
        assert grd.build_example(rec, random.Random(0), "swap", p_swap=0.0) is None


class TestSelectList:
    def test_used_always_included_and_order_kept(self):
        names = [f"n{i:02d}" for i in range(30)]
        lst, remap = grd.select_list(names, [3, 25], random.Random(1), max_list=8)
        assert len(lst) == 8
        assert "n03" in lst and "n25" in lst
        assert lst == sorted(lst)                  # original order preserved
        assert lst[remap[3]] == "n03" and lst[remap[25]] == "n25"


# ──────────────────────────────────────────────────────────────────────────────
# Config matching with the P1 control
# ──────────────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_p2_matched_with_existing_mlm_control(self):
        p2 = ContrastiveConfig.from_yaml("configs/phase3_p2_foodobert_grounding.yaml")
        ctl = ContrastiveConfig.from_yaml("configs/phase3_p1_foodobert_mlm_control.yaml")
        res = check_arms_matched([ctl, p2])
        assert res["matched"], res["mismatches"]
        assert p2.contrastive_weight == 0.0
        assert p2.grounding_weight == 1.0 and p2.swap_weight == 1.0
        assert ctl.grounding_weight == 0.0 and ctl.swap_weight == 0.0
        assert p2.init_from == ctl.init_from == "models/foodobert_v1"

    def test_mismatch_still_detected(self):
        a = ContrastiveConfig(grounding_weight=1.0)
        b = ContrastiveConfig(grounding_weight=1.0, max_steps=7)
        assert not check_arms_matched([a, b])["matched"]

    def test_validation(self):
        with pytest.raises(ValueError, match="grounding_micro_batch"):
            ContrastiveConfig(grounding_batch_size=30, grounding_micro_batch=16).validate()
        with pytest.raises(ValueError, match="p_swap"):
            ContrastiveConfig(p_swap=1.5).validate()
        with pytest.raises(ValueError, match="loss weight"):
            ContrastiveConfig(mlm_weight=0, contrastive_weight=0, grounding_weight=0,
                              swap_weight=0).validate()


# ──────────────────────────────────────────────────────────────────────────────
# Torch: spans, pooling, heads learn
# ──────────────────────────────────────────────────────────────────────────────

def _tok():
    pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    try:
        return tf.AutoTokenizer.from_pretrained("bert-base-uncased")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer unavailable: {e}")


class TestEncode:
    def test_spans_point_at_the_right_tokens(self):
        tok = _tok()
        ex = grd.build_example(REC, random.Random(3), "swap", p_swap=0.0)
        enc = grd.encode_example(tok, ex, 256)
        ids = enc["ids"]
        assert ids[0] == tok.cls_token_id and ids[-1] == tok.sep_token_id
        # each ingredient span decodes to (the start of) its name
        for name, sp in zip(ex["ingredients"], enc["ing_spans"]):
            assert sp is not None
            assert tok.decode(ids[sp[0]:sp[1]]).replace(" ", "") in name.replace(" ", "") + "x" * 50
        # each mention span decodes to the visible surface form
        surfaces = [t for t, is_m in ex["pieces"] if is_m]
        for surf, sp in zip(surfaces, enc["mention_spans"]):
            assert sp is not None
            assert tok.decode(ids[sp[0]:sp[1]]).replace(" ", "") == \
                tok.decode(tok(surf, add_special_tokens=False)["input_ids"]).replace(" ", "")

    def test_grounding_example_has_mask_tokens_at_mention_spans(self):
        tok = _tok()
        ex = grd.build_example(REC, random.Random(1), "ground")
        enc = grd.encode_example(tok, ex, 256)
        n_masks = sum(1 for t in enc["ids"] if t == tok.mask_token_id)
        assert n_masks >= 1

    def test_truncation_invalidates_far_spans(self):
        tok = _tok()
        ex = grd.build_example(REC, random.Random(3), "swap", p_swap=0.0)
        enc = grd.encode_example(tok, ex, 12)
        assert len(enc["ids"]) <= 12
        assert any(sp is None for sp in enc["ing_spans"] + enc["mention_spans"])


class TestPoolAndHeads:
    def test_span_pool_mean(self):
        torch = pytest.importorskip("torch")
        hidden = torch.arange(2 * 5 * 3, dtype=torch.float).reshape(2, 5, 3)
        spans = torch.tensor([[[1, 3], [0, 0]], [[2, 5], [4, 5]]])
        valid = torch.tensor([[True, False], [True, True]])
        out = grd.span_pool(hidden, spans, valid)
        assert torch.allclose(out[0, 0], hidden[0, 1:3].mean(0))
        assert torch.allclose(out[0, 1], torch.zeros(3))            # invalid -> 0
        assert torch.allclose(out[1, 0], hidden[1, 2:5].mean(0))
        assert torch.allclose(out[1, 1], hidden[1, 4])

    def test_collate_shapes_and_labels(self):
        torch = pytest.importorskip("torch")
        tok = _tok()
        encs = [grd.encode_example(tok, grd.build_example(REC, random.Random(s), "ground"), 256)
                for s in range(3)]
        b = grd.collate(encs, tok.pad_token_id)
        assert b["input_ids"].shape[0] == 3
        assert b["ing_spans"].shape == (3, grd.MAX_LIST, 2)
        assert b["ing_valid"].dtype == torch.bool
        assert float(b["ing_labels"].sum()) >= 3                     # >=1 positive each

    def test_heads_learn_grounding_and_swap_on_tiny_model(self):
        torch = pytest.importorskip("torch")
        tf = pytest.importorskip("transformers")
        tok = _tok()
        cfg = tf.BertConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2,
                            num_attention_heads=2, intermediate_size=128,
                            hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
        torch.manual_seed(0)
        enc_model = tf.BertModel(cfg)
        heads = grd.make_heads(64)
        params = list(enc_model.parameters()) + list(heads.parameters())
        opt = torch.optim.AdamW(params, lr=2e-3)
        rng = random.Random(0)
        g_enc = [grd.encode_example(tok, e, 128)
                 for e in (grd.build_example(REC, rng, "ground") for _ in range(24)) if e]
        s_enc = [grd.encode_example(tok, e, 128)
                 for e in (grd.build_example(REC, rng, "swap", p_swap=0.5) for _ in range(24)) if e]
        gb = grd.collate(g_enc, tok.pad_token_id)
        sb = grd.collate(s_enc, tok.pad_token_id)
        first = last = None
        for it in range(60):
            opt.zero_grad()
            hg = enc_model(input_ids=gb["input_ids"],
                           attention_mask=gb["attention_mask"]).last_hidden_state
            hs = enc_model(input_ids=sb["input_ids"],
                           attention_mask=sb["attention_mask"]).last_hidden_state
            loss = grd.grounding_loss(heads, hg, gb) + grd.swap_loss(heads, hs, sb)
            loss.backward()
            opt.step()
            first = float(loss) if first is None else first
            last = float(loss)
        assert last < 0.6 * first, (first, last)
