"""Tests for the gold-substrate extension and the blind span-annotation tooling."""

import csv
import gzip
import json

import pytest

from src.extraction import gold_annotation as ga
from src.extraction.gold import extend_gold_substrate, read_gold_todo
from src.extraction.labeling import tokenize_with_offsets

# ──────────────────────────────────────────────────────────────────────────────
# extend_gold_substrate
# ──────────────────────────────────────────────────────────────────────────────


def _write_corpus(path, recipes):
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for rec in recipes:
            fh.write(json.dumps(rec) + "\n")


def _write_gold_todo(path, rows):
    fields = ["gold_id", "recipe_id", "sent_idx", "overlap_subset", "text", "tokens",
              "prefilled_tags", "corrected_tags"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "corrected_tags": ""})


@pytest.fixture
def tiny_gold(tmp_path):
    recipes = [
        {"id": 1, "partition": "train", "ner": ["flour"],
         "instructions": ["Sift the flour into a bowl.", "Bake for 20 minutes."]},
        {"id": 2, "partition": "test", "ner": ["butter", "sugar"],
         "instructions": ["Cream the butter and sugar.", "Short.", "Chill the dough well."]},
        {"id": 3, "partition": "test", "ner": ["milk"],
         "instructions": ["Heat the milk in a saucepan.", "Pour into a bowl and serve."]},
        {"id": 4, "partition": "val", "ner": ["eggs"],
         "instructions": ["Beat the eggs until frothy."]},
    ]
    corpus = tmp_path / "clean.jsonl.gz"
    _write_corpus(corpus, recipes)
    todo = tmp_path / "gold_todo.csv"
    _write_gold_todo(todo, [{
        "gold_id": 0, "recipe_id": 2, "sent_idx": 0, "overlap_subset": "True",
        "text": "Cream the butter and sugar.", "tokens": "Cream the butter and sugar .",
        "prefilled_tags": "B-PROCESS O B-INGREDIENT O B-INGREDIENT O",
    }])
    return corpus, todo, tmp_path / "work"


class TestExtendGoldSubstrate:
    def test_keeps_existing_and_adds_new_test_sentences(self, tiny_gold):
        corpus, todo, work = tiny_gold
        stats = extend_gold_substrate(clean_path=corpus, gold_todo_csv=todo,
                                      work_dir=work, n_new=10, seed=43)
        rows = [json.loads(x) for x in (work / "substrate_1000.jsonl").read_text().splitlines()]
        # Only 3 eligible new test sentences exist (one is too short, one already used).
        assert stats["n_existing"] == 1 and stats["n_new"] == 3 and len(rows) == 4
        assert rows[0]["gold_id"] == 0 and rows[0]["overlap_subset"] is True
        assert rows[0]["tokens"] == ["Cream", "the", "butter", "and", "sugar", "."]
        new = rows[1:]
        assert [r["gold_id"] for r in new] == [1, 2, 3]
        assert {r["recipe_id"] for r in new} <= {2, 3}            # test partition only
        assert all(r["overlap_subset"] is False for r in new)
        keys = {(r["recipe_id"], r["sent_idx"]) for r in rows}
        assert len(keys) == len(rows)                               # no duplicates
        assert all(len(r["text"].strip()) >= 10 for r in new)
        for r in new:
            assert r["tokens"] == [t for t, _, _ in tokenize_with_offsets(r["text"])]
            assert "tags" not in r and "prefilled_tags" not in r     # blind substrate

    def test_prefill_written_separately_and_aligned(self, tiny_gold):
        corpus, todo, work = tiny_gold
        extend_gold_substrate(clean_path=corpus, gold_todo_csv=todo, work_dir=work,
                              n_new=10, seed=43)
        subs = {json.loads(x)["gold_id"]: json.loads(x)
                for x in (work / "substrate_1000.jsonl").read_text().splitlines()}
        pre = {json.loads(x)["gold_id"]: json.loads(x)["tags"]
               for x in (work / "silver_prefill.jsonl").read_text().splitlines()}
        assert set(pre) == set(subs)
        assert pre[0] == ["B-PROCESS", "O", "B-INGREDIENT", "O", "B-INGREDIENT", "O"]
        for gid, row in subs.items():
            assert len(pre[gid]) == len(row["tokens"])

    def test_seed_is_reproducible(self, tiny_gold):
        corpus, todo, work = tiny_gold
        extend_gold_substrate(clean_path=corpus, gold_todo_csv=todo, work_dir=work,
                              n_new=2, seed=43)
        first = (work / "substrate_1000.jsonl").read_text()
        extend_gold_substrate(clean_path=corpus, gold_todo_csv=todo, work_dir=work,
                              n_new=2, seed=43)
        assert (work / "substrate_1000.jsonl").read_text() == first

    def test_read_gold_todo_types(self, tiny_gold):
        _, todo, _ = tiny_gold
        rows = read_gold_todo(todo)
        assert rows[0]["recipe_id"] == 2 and rows[0]["overlap_subset"] is True
        assert rows[0]["tokens"][0] == "Cream"


# ──────────────────────────────────────────────────────────────────────────────
# Span validation + BIO2 conversion
# ──────────────────────────────────────────────────────────────────────────────

SUBSTRATE = {
    5: {"gold_id": 5, "tokens": ["Preheat", "oven", "to", "350", "°", "F", "."],
        "overlap_subset": True, "text": "Preheat oven to 350°F."},
    6: {"gold_id": 6, "tokens": ["Add", "brown", "sugar", "."],
        "overlap_subset": False, "text": "Add brown sugar."},
}


class TestValidateRecords:
    def test_valid_batch(self):
        recs = [{"gold_id": 5, "spans": [[0, 0, "PROCESS", "Preheat"], [1, 1, "UTENSIL"]]},
                {"gold_id": 6, "spans": [[0, 0, "PROCESS"], [1, 2, "INGREDIENT", "brown sugar"]],
                 "notes": "ok"}]
        assert ga.validate_records(recs, SUBSTRATE, [5, 6]) == []

    def test_out_of_range_and_reversed(self):
        recs = [{"gold_id": 6, "spans": [[2, 4, "INGREDIENT"], [2, 1, "STATE"]]}]
        problems = ga.validate_records(recs, SUBSTRATE)
        assert len(problems) == 2 and all("out of range" in p for p in problems)

    def test_overlap_detected(self):
        recs = [{"gold_id": 6, "spans": [[1, 2, "INGREDIENT"], [2, 2, "STATE"]]}]
        assert any("overlapping" in p for p in ga.validate_records(recs, SUBSTRATE))

    def test_bad_label(self):
        recs = [{"gold_id": 6, "spans": [[1, 2, "FOOD"]]}]
        assert any("unknown label" in p for p in ga.validate_records(recs, SUBSTRATE))

    def test_surface_mismatch(self):
        recs = [{"gold_id": 6, "spans": [[1, 1, "INGREDIENT", "brown sugar"]]}]
        assert any("surface mismatch" in p for p in ga.validate_records(recs, SUBSTRATE))

    def test_missing_duplicate_and_unexpected_ids(self):
        recs = [{"gold_id": 6, "spans": []}, {"gold_id": 6, "spans": []},
                {"gold_id": 99, "spans": []}]
        problems = ga.validate_records(recs, SUBSTRATE, [5, 6])
        text = " | ".join(problems)
        assert "appears 2 times" in text
        assert "missing gold_ids: [5]" in text
        assert "not in substrate" in text

    def test_unknown_key(self):
        recs = [{"gold_id": 6, "spans": [], "tags": ["O"]}]
        assert any("unknown keys" in p for p in ga.validate_records(recs, SUBSTRATE))


class TestBio2Conversion:
    def test_spans_to_bio2(self):
        tags = ga.spans_to_bio2(4, [[0, 0, "PROCESS"], [1, 2, "INGREDIENT", "brown sugar"]])
        assert tags == ["B-PROCESS", "B-INGREDIENT", "I-INGREDIENT", "O"]

    def test_adjacent_same_label_spans_stay_separate(self):
        tags = ga.spans_to_bio2(3, [[0, 0, "INGREDIENT"], [1, 2, "INGREDIENT"]])
        assert tags == ["B-INGREDIENT", "B-INGREDIENT", "I-INGREDIENT"]

    def test_empty(self):
        assert ga.spans_to_bio2(2, []) == ["O", "O"]

    def test_load_validated_tags_raises_on_problems(self, tmp_path):
        p = tmp_path / "a_00.jsonl"
        p.write_text(json.dumps({"gold_id": 6, "spans": [[9, 9, "STATE"]]}) + "\n")
        with pytest.raises(ValueError):
            ga.load_validated_tags(p, SUBSTRATE, [6])

    def test_load_validated_tags(self, tmp_path):
        p = tmp_path / "a_00.jsonl"
        p.write_text(json.dumps({"gold_id": 6, "spans": [[1, 2, "INGREDIENT"]]}) + "\n")
        assert ga.load_validated_tags(p, SUBSTRATE, [6]) == {
            6: ["O", "B-INGREDIENT", "I-INGREDIENT", "O"]}

    def test_render_annotation(self):
        out = ga.render_annotation(SUBSTRATE[5]["tokens"], [[0, 0, "PROCESS"], [1, 1, "UTENSIL"]])
        assert out == "[Preheat]/PRO [oven]/UTE to 350 ° F ."


class TestBatchPlan:
    def test_plan_covers_all_and_overlap(self):
        substrate = {g: {"gold_id": g, "tokens": ["x"], "text": "x",
                         "overlap_subset": g < 4} for g in range(10)}
        plan = ga.plan_batches(substrate, pass_a_size=3, pass_b_size=3)
        a_ids = [g for k, v in plan.items() if k.startswith("a_") for g in v]
        b_ids = [g for k, v in plan.items() if k.startswith("b_") for g in v]
        assert a_ids == list(range(10))
        assert sorted(b_ids) == [0, 1, 2, 3]

    def test_rendered_input_has_no_tags(self, tmp_path):
        ga.write_batch_inputs(SUBSTRATE, tmp_path)
        text = (tmp_path / "a_00.txt").read_text()
        assert "[0]Preheat [1]oven" in text
        assert "B-" not in text and "prefill" not in text.lower()
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        assert manifest["batches"]["a_00"] == [5, 6]
        assert manifest["batches"]["b_00"] == [5]
