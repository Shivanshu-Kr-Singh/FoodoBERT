"""Tests for Phase-3 / P1 (contrastive multi-view continuation).

Torch-free: config validation, arm-matching, text rendering, title
normalisation, false-negative pairs, plan.

Torch (skipped without torch / the cached bert-base-uncased tokenizer): the
InfoNCE loss behaves as expected, and — the key correctness property — the
GradCache step produces the SAME parameter gradients as a direct, non-cached
full-batch InfoNCE backward, with dropout ON (which only holds if the RNG
save/restore makes the two forward passes identical).
"""

import pytest

from src.training.contrastive_pretrain import (
    VIEWS,
    ContrastiveConfig,
    check_arms_matched,
    normalize_title,
    plan_p1,
    render_mlm_text,
    same_title_pairs,
    view_texts,
)

ARM_CONFIGS = [
    "configs/phase3_p1_foodobert_contrastive.yaml",
    "configs/phase3_p1_foodobert_mlm_control.yaml",
    "configs/phase3_p1_cookbert_contrastive.yaml",
    "configs/phase3_p1_bertbase_contrastive.yaml",
]

REC = {"title": "No-Bake Nut Cookies", "ingredients": ["brown sugar", "milk", None],
       "steps": ["Mix sugar and milk.", "Boil 5 minutes."]}


# ──────────────────────────────────────────────────────────────────────────────
# Torch-free
# ──────────────────────────────────────────────────────────────────────────────

class TestText:
    def test_view_texts(self):
        v = view_texts(REC)
        assert v == {"title": "No-Bake Nut Cookies", "ingredients": "brown sugar, milk",
                     "instructions": "Mix sugar and milk. Boil 5 minutes."}

    def test_view_texts_nan_title(self):
        assert view_texts({"title": float("nan"), "ingredients": ["x"], "steps": ["y"]})["title"] == ""

    def test_render_mlm_text_variant_b_format(self):
        assert render_mlm_text(REC) == ("No-Bake Nut Cookies Ingredients: brown sugar, milk "
                                        "Instructions: Mix sugar and milk. Boil 5 minutes.")

    def test_normalize_title(self):
        assert normalize_title("Chicken  Casserole!") == normalize_title("chicken casserole")
        assert normalize_title(None) == ""

    def test_same_title_pairs(self):
        titles = ["Chicken Casserole", "Soup", "chicken casserole!", "Pie", ""]
        assert set(same_title_pairs(titles)) == {(0, 2), (2, 0)}

    def test_same_title_pairs_ignores_empty(self):
        assert same_title_pairs(["", "", "x"]) == []


class TestConfig:
    def test_all_arm_configs_load(self):
        cfgs = [ContrastiveConfig.from_yaml(p) for p in ARM_CONFIGS]
        assert [c.contrastive_weight for c in cfgs] == [1.0, 0.0, 1.0, 1.0]
        assert cfgs[0].init_from == cfgs[1].init_from == "models/foodobert_v1"
        assert cfgs[2].init_from == "models/external/cookbert/CookBERT-checkpoint"
        assert cfgs[3].init_from == "bert-base-uncased"
        assert len({c.output_dir for c in cfgs}) == 4

    def test_arms_matched(self):
        cfgs = [ContrastiveConfig.from_yaml(p) for p in ARM_CONFIGS]
        res = check_arms_matched(cfgs)
        assert res["matched"], res["mismatches"]

    def test_mismatch_detected(self):
        a = ContrastiveConfig()
        b = ContrastiveConfig(max_steps=999)
        res = check_arms_matched([a, b])
        assert not res["matched"]
        assert "max_steps" in res["mismatches"]

    def test_validate_rejects_bad_chunking(self):
        with pytest.raises(ValueError, match="contrastive_chunk"):
            ContrastiveConfig(contrastive_batch_size=100, contrastive_chunk=32).validate()

    def test_validate_rejects_bad_micro_batch(self):
        with pytest.raises(ValueError, match="mlm_micro_batch"):
            ContrastiveConfig(mlm_batch_size=30, mlm_micro_batch=8).validate()

    def test_validate_rejects_all_zero_weights(self):
        with pytest.raises(ValueError, match="loss weight"):
            ContrastiveConfig(contrastive_weight=0.0, mlm_weight=0.0).validate()

    def test_plan_control_sees_no_contrastive(self):
        p = plan_p1(ContrastiveConfig(contrastive_weight=0.0))
        assert p["contrastive_recipes_seen"] == 0
        assert p["mlm_docs_seen"] == 10_000 * 32


# ──────────────────────────────────────────────────────────────────────────────
# Torch: loss + GradCache exactness
# ──────────────────────────────────────────────────────────────────────────────

def _tiny_model_and_tok():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("bert-base-uncased")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer unavailable: {e}")
    cfg = transformers.BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=2,
                                  num_attention_heads=2, intermediate_size=64,
                                  hidden_dropout_prob=0.2, attention_probs_dropout_prob=0.2)
    torch.manual_seed(0)
    model = transformers.BertForMaskedLM(cfg)
    return torch, model, tok


def _views(n):
    return {
        "title": [f"recipe number {i} soup" for i in range(n)],
        "ingredients": [f"onion, carrot, salt {i}" for i in range(n)],
        "instructions": [f"chop the onion then boil for {i} minutes and serve hot" for i in range(n)],
    }


class TestLoss:
    def test_info_nce_low_for_aligned_views(self):
        torch = pytest.importorskip("torch")
        from src.training.contrastive_pretrain import multiview_info_nce

        e = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
        aligned = multiview_info_nce({v: e for v in VIEWS}, temperature=0.05)
        rand = multiview_info_nce({v: torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
                                   for v in VIEWS}, temperature=0.05)
        assert float(aligned) < float(rand)
        assert float(aligned) < 0.1

    def test_false_negative_mask_changes_loss(self):
        torch = pytest.importorskip("torch")
        from src.training.contrastive_pretrain import multiview_info_nce

        torch.manual_seed(1)
        emb = {v: torch.nn.functional.normalize(torch.randn(4, 8), dim=-1) for v in VIEWS}
        a = multiview_info_nce(emb, temperature=0.1)
        b = multiview_info_nce(emb, temperature=0.1, fn_pairs=[(0, 1), (1, 0)])
        assert float(b) < float(a)  # removing a negative can only lower the loss
        assert torch.isfinite(b)


class TestGradCache:
    def test_matches_direct_backward_with_dropout(self):
        torch, model, tok = _tiny_model_and_tok()
        import contextlib

        from src.training.contrastive_pretrain import (
            _encode,
            grad_cache_contrastive_step,
            multiview_info_nce,
        )

        cfg = ContrastiveConfig(contrastive_batch_size=8, contrastive_chunk=2, temperature=0.1,
                                view_max_length={"title": 16, "ingredients": 16,
                                                 "instructions": 24})
        views = _views(8)
        device = torch.device("cpu")
        model.train()  # dropout ON
        enc = model.base_model

        # Direct: embed every chunk WITH grad, in the same order GradCache uses.
        torch.manual_seed(123)
        model.zero_grad()
        embs = {v: torch.cat([_encode(enc, tok, views[v][s:s + 2], cfg.view_max_length[v],
                                      device, contextlib.nullcontext)
                              for s in range(0, 8, 2)]) for v in VIEWS}
        loss = multiview_info_nce(embs, temperature=0.1)
        loss.backward()
        direct = {n: p.grad.clone() for n, p in enc.named_parameters() if p.grad is not None}
        direct_loss = float(loss.detach())

        # GradCache from the same RNG state.
        torch.manual_seed(123)
        model.zero_grad()
        gc_loss = grad_cache_contrastive_step(enc, tok, views, cfg, device,
                                              contextlib.nullcontext, weight=1.0)
        cached = {n: p.grad.clone() for n, p in enc.named_parameters() if p.grad is not None}

        assert gc_loss == pytest.approx(direct_loss, rel=1e-5)
        assert set(cached) == set(direct)
        for n in direct:
            assert torch.allclose(cached[n], direct[n], atol=1e-6, rtol=1e-4), n

    def test_weight_scales_gradients(self):
        torch, model, tok = _tiny_model_and_tok()
        import contextlib

        from src.training.contrastive_pretrain import grad_cache_contrastive_step

        cfg = ContrastiveConfig(contrastive_batch_size=4, contrastive_chunk=2,
                                view_max_length={"title": 16, "ingredients": 16,
                                                 "instructions": 16})
        model.eval()  # deterministic
        enc = model.base_model
        views = _views(4)
        grads = []
        for w in (1.0, 0.5):
            model.zero_grad()
            grad_cache_contrastive_step(enc, tok, views, cfg, torch.device("cpu"),
                                        contextlib.nullcontext, weight=w)
            grads.append(next(p.grad.clone() for p in enc.parameters() if p.grad is not None))
        assert torch.allclose(grads[1], grads[0] * 0.5, atol=1e-7)
