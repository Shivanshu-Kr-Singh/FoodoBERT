"""Torch-free tests for the Week-10 NER fine-tuning scaffolding.

Covers config load/validate, deterministic cross-shard silver sampling, and
the subword-alignment / first-subword-decode helpers. None of this needs
torch, transformers, or network access.
"""

import pytest

from src.evaluation.gold_ner import SILVER_LABELS
from src.evaluation.ner_finetune import (
    N_SILVER_SHARDS,
    SILVER_SHARD_SIZE,
    NerFinetuneConfig,
    align_tags_to_subwords,
    build_label_maps,
    decode_predictions_to_tokens,
    sample_silver_sentence_ids,
)

CONFIG_PATH = "configs/week10_ner_finetune.yaml"


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_loads_yaml(self):
        c = NerFinetuneConfig.from_yaml(CONFIG_PATH)
        assert c.n_train_sentences == 100_000
        assert c.silver_seed == 42
        assert c.num_train_epochs == 3
        assert c.learning_rate == pytest.approx(3e-5)
        assert c.per_device_train_batch_size == 16
        assert c.max_length == 128
        assert c.seeds == [42, 43, 44]
        assert c.eval_batch_size == 32

    def test_defaults_match_yaml(self):
        # The dataclass defaults are the documented brief values, independent
        # of the YAML file actually loading correctly.
        c = NerFinetuneConfig()
        assert c.n_train_sentences == 100_000
        assert c.seeds == [42, 43, 44]

    def test_validate_ok(self):
        NerFinetuneConfig.from_yaml(CONFIG_PATH).validate()  # must not raise

    def test_validate_rejects_too_many_sentences(self):
        c = NerFinetuneConfig(n_train_sentences=N_SILVER_SHARDS * SILVER_SHARD_SIZE + 1)
        with pytest.raises(ValueError):
            c.validate()

    def test_validate_rejects_zero_epochs(self):
        c = NerFinetuneConfig(num_train_epochs=0)
        with pytest.raises(ValueError):
            c.validate()

    def test_validate_rejects_empty_seeds(self):
        c = NerFinetuneConfig(seeds=[])
        with pytest.raises(ValueError):
            c.validate()

    def test_validate_rejects_bad_learning_rate(self):
        c = NerFinetuneConfig(learning_rate=0.0)
        with pytest.raises(ValueError):
            c.validate()

    def test_from_yaml_ignores_unknown_keys(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        p.write_text("n_train_sentences: 500\nsome_future_field: 123\n")
        c = NerFinetuneConfig.from_yaml(p)
        assert c.n_train_sentences == 500


# ──────────────────────────────────────────────────────────────────────────────
# Label maps
# ──────────────────────────────────────────────────────────────────────────────

class TestLabelMaps:
    def test_nine_labels(self):
        label2id, id2label = build_label_maps(SILVER_LABELS)
        assert len(label2id) == 9  # O + B-/I- x 4
        assert label2id["O"] == 0
        for lab in SILVER_LABELS:
            assert f"B-{lab}" in label2id
            assert f"I-{lab}" in label2id

    def test_id2label_is_inverse(self):
        label2id, id2label = build_label_maps(SILVER_LABELS)
        for tag, i in label2id.items():
            assert id2label[i] == tag

    def test_cuisine_excluded(self):
        label2id, _ = build_label_maps(SILVER_LABELS)
        assert "B-CUISINE" not in label2id
        assert "I-CUISINE" not in label2id


# ──────────────────────────────────────────────────────────────────────────────
# Deterministic silver sampling
# ──────────────────────────────────────────────────────────────────────────────

class TestSilverSampling:
    def test_same_seed_same_ids(self):
        a = sample_silver_sentence_ids(1000, seed=42)
        b = sample_silver_sentence_ids(1000, seed=42)
        assert a == b

    def test_different_seed_different_ids(self):
        a = sample_silver_sentence_ids(1000, seed=42)
        b = sample_silver_sentence_ids(1000, seed=43)
        assert a != b

    def test_no_duplicates(self):
        pairs = sample_silver_sentence_ids(5000, seed=42)
        assert len(pairs) == len(set(pairs))

    def test_count_matches_request(self):
        pairs = sample_silver_sentence_ids(1234, seed=7)
        assert len(pairs) == 1234

    def test_spans_multiple_shards(self):
        pairs = sample_silver_sentence_ids(5000, seed=42)
        shards_touched = {shard for shard, _ in pairs}
        assert len(shards_touched) > 1

    def test_within_shard_bounds(self):
        pairs = sample_silver_sentence_ids(2000, seed=1)
        for shard_idx, local_idx in pairs:
            assert 0 <= shard_idx < N_SILVER_SHARDS
            assert 0 <= local_idx < SILVER_SHARD_SIZE

    def test_sorted_by_shard_then_line(self):
        pairs = sample_silver_sentence_ids(3000, seed=5)
        assert pairs == sorted(pairs)

    def test_rejects_n_larger_than_corpus(self):
        with pytest.raises(ValueError):
            sample_silver_sentence_ids(N_SILVER_SHARDS * SILVER_SHARD_SIZE + 1, seed=42)

    def test_zero_is_allowed(self):
        assert sample_silver_sentence_ids(0, seed=42) == []

    def test_full_corpus_is_allowed(self):
        pairs = sample_silver_sentence_ids(N_SILVER_SHARDS * SILVER_SHARD_SIZE, seed=42)
        assert len(pairs) == N_SILVER_SHARDS * SILVER_SHARD_SIZE


# ──────────────────────────────────────────────────────────────────────────────
# Subword alignment (training-time labeling)
# ──────────────────────────────────────────────────────────────────────────────

class TestAlignTagsToSubwords:
    def test_one_subword_per_token(self):
        # "cut the onions" -> 3 tokens, each a single subword, no special
        # tokens in this hand-written word_ids list.
        word_ids = [0, 1, 2]
        tags = ["B-PROCESS", "O", "B-INGREDIENT"]
        label2id, _ = build_label_maps(SILVER_LABELS)
        aligned = align_tags_to_subwords(word_ids, tags, label2id)
        assert aligned == [label2id["B-PROCESS"], label2id["O"], label2id["B-INGREDIENT"]]

    def test_special_tokens_get_ignored(self):
        # [CLS] cut the onions [SEP] -> word_ids has None at both ends.
        word_ids = [None, 0, 1, 2, None]
        tags = ["B-PROCESS", "O", "B-INGREDIENT"]
        label2id, _ = build_label_maps(SILVER_LABELS)
        aligned = align_tags_to_subwords(word_ids, tags, label2id)
        assert aligned == [-100, label2id["B-PROCESS"], label2id["O"], label2id["B-INGREDIENT"], -100]

    def test_multi_subword_original_token(self):
        # "saucepan" wordpiece-splits into ["sauce", "##pan"] -> both map to
        # word_id 0; only the FIRST gets the real label, the second is -100.
        word_ids = [None, 0, 0, 1, None]  # [CLS] sauce ##pan . [SEP]
        tags = ["B-UTENSIL", "O"]
        label2id, _ = build_label_maps(SILVER_LABELS)
        aligned = align_tags_to_subwords(word_ids, tags, label2id)
        assert aligned == [-100, label2id["B-UTENSIL"], -100, label2id["O"], -100]

    def test_cookbert_style_larger_vocab_label_ids_unaffected(self):
        # CookBERT's tokenizer has a much larger (expanded) vocab, but the
        # label id space is always the same 9 BIO2 ids regardless of which
        # model's tokenizer produced the word_ids/subword split -- the label
        # schema is model-independent. Simulate a CookBERT-style split where
        # a culinary term that is a single wordpiece for stock BERT splits
        # into 3 subwords for a (hypothetically differently-expanded)
        # tokenizer, to confirm only the first subword ever carries a label
        # no matter how many subwords follow.
        word_ids = [None, 0, 0, 0, 1, 2, None]  # [CLS] de ##gla ##ze the pan [SEP]
        tags = ["B-PROCESS", "O", "B-UTENSIL"]
        label2id, _ = build_label_maps(SILVER_LABELS)
        aligned = align_tags_to_subwords(word_ids, tags, label2id)
        assert aligned == [
            -100, label2id["B-PROCESS"], -100, -100,
            label2id["O"], label2id["B-UTENSIL"], -100,
        ]

    def test_consecutive_i_tag_multi_token_span(self):
        # "brown sugar" -> B-INGREDIENT I-INGREDIENT, each its own token,
        # each a single subword.
        word_ids = [None, 0, 1, None]
        tags = ["B-INGREDIENT", "I-INGREDIENT"]
        label2id, _ = build_label_maps(SILVER_LABELS)
        aligned = align_tags_to_subwords(word_ids, tags, label2id)
        assert aligned == [-100, label2id["B-INGREDIENT"], label2id["I-INGREDIENT"], -100]


# ──────────────────────────────────────────────────────────────────────────────
# First-subword prediction propagation (inference-time decoding)
# ──────────────────────────────────────────────────────────────────────────────

class TestDecodePredictionsToTokens:
    def test_one_subword_per_token(self):
        _, id2label = build_label_maps(SILVER_LABELS)
        word_ids = [None, 0, 1, 2, None]
        predicted_ids = [
            _label_id("O"), _label_id("B-PROCESS"), _label_id("O"),
            _label_id("B-INGREDIENT"), _label_id("O"),
        ]
        tags = decode_predictions_to_tokens(word_ids, predicted_ids, id2label, n_tokens=3)
        assert tags == ["B-PROCESS", "O", "B-INGREDIENT"]

    def test_multi_subword_token_takes_first_subword_prediction(self):
        _, id2label = build_label_maps(SILVER_LABELS)
        # word 0 = "sauce"/"##pan" (2 subwords): model predicts B-UTENSIL on
        # the first subword and (hypothetically) something else on the
        # second -- only the FIRST prediction must be kept for word 0.
        word_ids = [None, 0, 0, 1, None]
        predicted_ids = [
            _label_id("O"),                 # [CLS] -- ignored (wid None)
            _label_id("B-UTENSIL"),          # "sauce" (first subword of word 0)
            _label_id("I-INGREDIENT"),       # "##pan" (second subword of word 0) -- must be ignored
            _label_id("O"),                  # "."
            _label_id("O"),                  # [SEP] -- ignored
        ]
        tags = decode_predictions_to_tokens(word_ids, predicted_ids, id2label, n_tokens=2)
        assert tags == ["B-UTENSIL", "O"]

    def test_truncated_tokens_default_to_o(self):
        # Only 2 of 3 original tokens survived truncation (word_ids never
        # mentions word_id 2) -- the missing original token must default to O.
        _, id2label = build_label_maps(SILVER_LABELS)
        word_ids = [None, 0, 1, None]
        predicted_ids = [_label_id("O"), _label_id("B-PROCESS"), _label_id("O"), _label_id("O")]
        tags = decode_predictions_to_tokens(word_ids, predicted_ids, id2label, n_tokens=3)
        assert tags == ["B-PROCESS", "O", "O"]

    def test_cookbert_style_three_subword_token(self):
        _, id2label = build_label_maps(SILVER_LABELS)
        word_ids = [None, 0, 0, 0, 1, 2, None]
        predicted_ids = [
            _label_id("O"),
            _label_id("B-PROCESS"),   # first subword of "deglaze" -- kept
            _label_id("I-PROCESS"),   # second subword -- ignored
            _label_id("O"),           # third subword -- ignored
            _label_id("O"),           # "the"
            _label_id("B-UTENSIL"),   # "pan"
            _label_id("O"),
        ]
        tags = decode_predictions_to_tokens(word_ids, predicted_ids, id2label, n_tokens=3)
        assert tags == ["B-PROCESS", "O", "B-UTENSIL"]

    def test_round_trip_with_align_tags_to_subwords(self):
        # Encode then "predict perfectly" (feed the gold ids straight back
        # through decode) and confirm we recover the original tags exactly.
        label2id, id2label = build_label_maps(SILVER_LABELS)
        word_ids = [None, 0, 0, 1, 2, None]
        tags = ["B-UTENSIL", "O", "B-INGREDIENT"]
        aligned = align_tags_to_subwords(word_ids, tags, label2id)
        # A "perfect model" predicts the aligned label where defined, and
        # something arbitrary (never read) at -100 positions.
        predicted_ids = [label2id["O"] if a == -100 else a for a in aligned]
        decoded = decode_predictions_to_tokens(word_ids, predicted_ids, id2label, n_tokens=3)
        assert decoded == tags


def _label_id(tag: str) -> int:
    label2id, _ = build_label_maps(SILVER_LABELS)
    return label2id[tag]
