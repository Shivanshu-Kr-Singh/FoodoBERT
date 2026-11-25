"""Tests for gold-set agreement, inventory and assembly (synthetic work dir)."""

import csv
import json

import pytest

from src.extraction import gold_finalize as gf
from src.extraction.gold_annotation import write_batch_inputs


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def work(tmp_path):
    """3 sentences; gold_id 0-1 overlap; tiny batches via a custom manifest."""
    gold_dir = tmp_path / "gold"
    work = gold_dir / "work"
    substrate = [
        {"gold_id": 0, "recipe_id": 10, "sent_idx": 0, "overlap_subset": True,
         "text": "Heat the oil.", "tokens": ["Heat", "the", "oil", "."]},
        {"gold_id": 1, "recipe_id": 10, "sent_idx": 1, "overlap_subset": True,
         "text": "Add chopped onion.", "tokens": ["Add", "chopped", "onion", "."]},
        {"gold_id": 2, "recipe_id": 11, "sent_idx": 0, "overlap_subset": False,
         "text": "Use medium heat.", "tokens": ["Use", "medium", "heat", "."]},
    ]
    _jsonl(work / "substrate_1000.jsonl", substrate)
    write_batch_inputs({r["gold_id"]: r for r in substrate}, work / "inputs")
    _jsonl(work / "pass_a" / "a_00.jsonl", [
        {"gold_id": 0, "spans": [[0, 0, "PROCESS"], [2, 2, "INGREDIENT"]]},
        {"gold_id": 1, "spans": [[0, 0, "PROCESS"], [1, 2, "INGREDIENT"]]},
        {"gold_id": 2, "spans": []},
    ])
    _jsonl(work / "pass_b" / "b_00.jsonl", [
        {"gold_id": 0, "spans": [[0, 0, "PROCESS"], [2, 2, "INGREDIENT"]]},
        {"gold_id": 1, "spans": [[0, 0, "PROCESS"], [1, 1, "STATE"], [2, 2, "INGREDIENT"]]},
    ])
    fields = ["gold_id", "recipe_id", "sent_idx", "overlap_subset", "text", "tokens",
              "prefilled_tags", "corrected_tags"]
    for ann in ("A", "B"):
        with open(gold_dir / f"overlap_annotator{ann}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for r in substrate[:2]:
                w.writerow({"gold_id": r["gold_id"], "recipe_id": r["recipe_id"],
                            "sent_idx": r["sent_idx"], "overlap_subset": True,
                            "text": r["text"], "tokens": " ".join(r["tokens"]),
                            "prefilled_tags": "", "corrected_tags": ""})
    _jsonl(work / "silver_prefill.jsonl", [
        {"gold_id": 0, "tags": ["B-PROCESS", "O", "B-INGREDIENT", "O"]},
        {"gold_id": 1, "tags": ["B-PROCESS", "B-STATE", "O", "O"]},
        {"gold_id": 2, "tags": ["O", "O", "B-PROCESS", "O"]},
    ])
    splits = tmp_path / "splits.csv"
    splits.write_text("id,content_hash,source,partition\n10,x,Gathered,test\n"
                      "11,y,Recipes1M,test\n12,z,Gathered,train\n")
    return work, gold_dir, splits


class TestAgreement:
    def test_run_agreement_fills_csvs_and_finds_disagreement(self, work):
        w, gold_dir, _ = work
        res = gf.run_agreement(w, gold_dir)
        assert res["n_overlap"] == 2
        assert res["disagreeing_gold_ids"] == [1]
        assert res["token_kappa"]["status"] == "computed"
        with open(gold_dir / "overlap_annotatorB.csv") as fh:
            rows = list(csv.DictReader(fh))
        assert rows[1]["corrected_tags"] == "B-PROCESS B-STATE B-INGREDIENT O"
        # A: PROCESS, ING(0); PROCESS, ING(1-2). B adds STATE(1) and ING(2-2).
        ent = res["entity_f1"]["micro"]
        assert (ent["tp"], ent["fp"], ent["fn"]) == (3, 2, 1)

    def test_final_tags_requires_adjudication(self, work):
        w, _, _ = work
        with pytest.raises(ValueError, match="without adjudication"):
            gf.final_tags(w)

    def test_final_tags_with_adjudication_and_audit(self, work):
        w, _, _ = work
        _jsonl(w / "adjudicated.jsonl", [
            {"gold_id": 1, "spans": [[0, 0, "PROCESS"], [1, 1, "STATE"], [2, 2, "INGREDIENT"]]}])
        _jsonl(w / "audit_fixes.jsonl", [{"gold_id": 2, "spans": [[2, 2, "UTENSIL"]]}])
        tags, info = gf.final_tags(w)
        assert tags[1] == ["B-PROCESS", "B-STATE", "B-INGREDIENT", "O"]
        assert tags[2] == ["O", "O", "B-UTENSIL", "O"]
        assert info["adjudicated_ids"] == [1] and info["audit_fixed_ids"] == [2]


class TestInventoryAndAssembly:
    def _adjudicate(self, w):
        _jsonl(w / "adjudicated.jsonl", [
            {"gold_id": 1, "spans": [[0, 0, "PROCESS"], [1, 1, "STATE"], [2, 2, "INGREDIENT"]]}])

    def test_label_inventory_flags_heat(self, work):
        w, _, _ = work
        self._adjudicate(w)
        tags, _ = gf.final_tags(w)
        substrate = gf.load_substrate(w / "substrate_1000.jsonl")
        inv = gf.label_inventory(substrate, tags)
        assert inv["heat"] == {"PROCESS": [0], "O": [2]}
        assert "oil" not in inv

    def test_assemble_and_silver(self, work):
        w, gold_dir, splits = work
        gf.run_agreement(w, gold_dir)
        self._adjudicate(w)
        manifest = gf.assemble(w, gold_dir, splits)
        rows = [json.loads(x) for x in (gold_dir / "gold_test_v1.jsonl").read_text().splitlines()]
        assert [r["gold_id"] for r in rows] == [0, 1, 2]
        assert rows[1]["adjudicated"] is True and rows[0]["adjudicated"] is False
        assert rows[1]["labels"] == ["INGREDIENT", "PROCESS", "STATE"]
        assert rows[2]["source"] == "Recipes1M" and rows[2]["n_spans"] == 0
        assert rows[0]["annotator"].startswith("llm:")
        assert manifest["n_sentences"] == 3
        assert manifest["label_distribution"]["PROCESS"]["spans"] == 2
        # no CUISINE span in either pass -> agreement F1 undefined, not 0.0
        per_label = manifest["agreement"]["entity_per_label_f1"]
        assert per_label["CUISINE"] is None
        assert per_label["PROCESS"] == 1.0
        assert (gold_dir / "gold_test_v1.csv").exists()
        res = gf.silver_vs_gold(w, gold_dir)
        proc = res["all_labels"]["per_label"]["PROCESS"]
        assert (proc["tp"], proc["fp"], proc["fn"]) == (2, 1, 0)
        assert 0 < res["token_accuracy"] < 1

    def test_assemble_rejects_non_test_recipes(self, work):
        w, gold_dir, splits = work
        self._adjudicate(w)
        splits.write_text("id,content_hash,source,partition\n10,x,G,test\n11,y,G,train\n")
        with pytest.raises(ValueError, match="test partition"):
            gf.assemble(w, gold_dir, splits)
