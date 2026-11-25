"""Tests for the Phase-3 / P0 pretraining-hygiene changes.

Config/plan tests are torch-free (CI-safe). The collator tests need
transformers + torch and are skipped when torch is absent; they pin the two
facts P0 rests on: whole-word masking forces 100% [MASK] in Transformers 5.x,
and the subword collator with mask/random_replace_prob gives a real 80/10/10
split with dynamic per-batch padding.
"""

import pytest

from src.training.config import DaptConfig, DataConfig, MlmConfig
from src.training.pretrain import check_compute_matched, plan_dapt

HYGIENE = "configs/phase3_p0_hygiene.yaml"
CONTROL = "configs/phase3_p0_control.yaml"


# ──────────────────────────────────────────────────────────────────────────────
# Configs
# ──────────────────────────────────────────────────────────────────────────────

class TestP0Configs:
    def test_hygiene_arm_settings(self):
        c = DaptConfig.from_yaml(HYGIENE)
        assert c.model.init_from == "models/foodobert_v1"
        assert c.data.dynamic_padding is True
        assert c.mlm.whole_word_masking is False
        assert c.mlm.mask_replace_prob == pytest.approx(0.8)
        assert c.mlm.random_replace_prob == pytest.approx(0.1)
        assert c.training.max_steps == 25000

    def test_control_arm_settings(self):
        c = DaptConfig.from_yaml(CONTROL)
        assert c.model.init_from == "models/foodobert_v1"
        assert c.data.dynamic_padding is False
        assert c.mlm.whole_word_masking is True
        assert c.mlm.mask_replace_prob is None
        assert c.mlm.random_replace_prob is None
        assert c.training.max_steps == 25000

    def test_arms_are_compute_matched(self):
        cm = check_compute_matched(DaptConfig.from_yaml(HYGIENE), DaptConfig.from_yaml(CONTROL))
        assert cm["compute_matched"] is True
        assert cm["fields"]["total_steps"]["arm_a"] == 25000

    def test_arms_differ_only_in_hygiene_knobs(self):
        h = DaptConfig.from_yaml(HYGIENE).to_dict()
        c = DaptConfig.from_yaml(CONTROL).to_dict()
        # Same optimisation everywhere except output dir / name.
        for k in ("learning_rate", "warmup_ratio", "weight_decay", "max_steps",
                  "per_device_train_batch_size", "gradient_accumulation_steps", "seed"):
            assert h["training"][k] == c["training"][k], k
        assert h["model"]["init_from"] == c["model"]["init_from"]
        assert h["data"]["train_file"] == c["data"]["train_file"]

    def test_week8_defaults_unchanged(self):
        # Week-8 config must still load with its original behaviour.
        c = DaptConfig.from_yaml("configs/week8_dapt.yaml")
        assert c.model.init_from is None
        assert c.data.dynamic_padding is False
        assert c.mlm.whole_word_masking is True
        assert c.training.max_steps is None


class TestValidationGuards:
    def test_wwm_with_replace_probs_rejected(self):
        c = DaptConfig()
        c.mlm = MlmConfig(whole_word_masking=True, mask_replace_prob=0.8)
        with pytest.raises(ValueError, match="whole_word_masking=false"):
            c.validate()

    def test_dynamic_padding_with_wwm_rejected(self):
        c = DaptConfig()
        c.data = DataConfig(dynamic_padding=True)
        c.mlm = MlmConfig(whole_word_masking=True)
        with pytest.raises(ValueError, match="dynamic_padding"):
            c.validate()

    def test_probs_summing_above_one_rejected(self):
        c = DaptConfig()
        c.mlm = MlmConfig(whole_word_masking=False, mask_replace_prob=0.8,
                          random_replace_prob=0.3)
        with pytest.raises(ValueError, match="<= 1"):
            c.validate()

    def test_nonpositive_max_steps_rejected(self):
        c = DaptConfig()
        c.training.max_steps = 0
        with pytest.raises(ValueError, match="max_steps"):
            c.validate()


class TestPlanMaxSteps:
    def test_plan_uses_max_steps(self):
        p = plan_dapt(DaptConfig.from_yaml(HYGIENE))
        assert p["total_steps"] == 25000
        assert p["warmup_steps"] == 2500
        # tokens = steps x effective batch x avg tokens/doc (172)
        assert p["total_tokens"] == 25000 * 32 * 172

    def test_plan_epoch_based_when_no_max_steps(self):
        c = DaptConfig.from_yaml("configs/week8_dapt.yaml")
        p = plan_dapt(c)
        if p["n_train_docs"]:  # corpus present locally
            assert p["total_steps"] == p["steps_per_epoch"] * c.training.num_train_epochs


# ──────────────────────────────────────────────────────────────────────────────
# Collators (need torch + transformers + a cached bert-base-uncased tokenizer)
# ──────────────────────────────────────────────────────────────────────────────

def _tokenizer():
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("bert-base-uncased")
    except Exception as e:  # noqa: BLE001 — offline CI without the cache
        pytest.skip(f"bert-base-uncased tokenizer unavailable: {e}")


def _split(collator, tok, features):
    out = collator(features)
    lab, inp = out["labels"], out["input_ids"]
    m = lab != -100
    n = int(m.sum())
    chosen, gold = inp[m], lab[m]
    mask = int((chosen == tok.mask_token_id).sum())
    keep = int((chosen == gold).sum())
    return out, n, mask / n, keep / n, (n - mask - keep) / n


class TestCollators:
    TEXT = "bring the water to a boil then add the pasta and cook until tender"

    def test_subword_8010_split(self):
        from src.training.data import make_mlm_collator

        tok = _tokenizer()
        coll = make_mlm_collator(tok, 0.15, whole_word_masking=False,
                                 mask_replace_prob=0.8, random_replace_prob=0.1)
        feats = [dict(tok(self.TEXT, return_special_tokens_mask=True)) for _ in range(400)]
        _, n, mask, keep, rand = _split(coll, tok, feats)
        assert n > 300
        assert 0.72 < mask < 0.88
        assert 0.04 < keep < 0.16
        assert 0.04 < rand < 0.16

    def test_dynamic_padding_pads_to_batch_max(self):
        from src.training.data import make_mlm_collator

        tok = _tokenizer()
        coll = make_mlm_collator(tok, 0.15, whole_word_masking=False,
                                 mask_replace_prob=0.8, random_replace_prob=0.1)
        texts = ["boil water", "cut the onions into small pieces and fry them", "salt"]
        feats = [dict(tok(t, return_special_tokens_mask=True)) for t in texts]
        out = coll(feats)
        longest = max(len(f["input_ids"]) for f in feats)
        assert out["input_ids"].shape == (3, longest)  # not padded to 512
