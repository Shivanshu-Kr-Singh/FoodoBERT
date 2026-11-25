"""Week 13b violation detector on tiny hand-made predictions (no model, no KG)."""
import pytest

from src.pipeline.loop import detect_violations, repair_tags, summarize

VOC = {"process": {"whisk", "chop"}, "utensil": {"bowl"}, "state": {"chopped"},
       "ingredient": {"egg", "cream"}}
# "cream" is also a process word elsewhere in real vocab; here it is only an ingredient.


def _tagged(tags_probs):
    return [[(t, p) for t, p in row] for row in tags_probs]


@pytest.mark.requires_local_data
def test_detects_and_repairs_each_rule():
    sents = [["whisk", "bowl", "egg"], ["finely", "chopped", "egg"], ["egg", "mash"]]
    tagged = _tagged([
        [("B-INGREDIENT", 0.95), ("B-INGREDIENT", 0.6), ("B-INGREDIENT", 0.9)],   # R1 x2
        [("B-STATE", 0.97), ("B-STATE", 0.8), ("O", 1.0)],                          # R2 on "finely" only
        [("O", 1.0), ("B-PROCESS", 0.5)],                                           # R3 "mash"
    ])
    v = detect_violations(sents, tagged, VOC)
    got = {(x.sentence, x.surface, x.rule, x.repair) for x in v}
    assert got == {(0, "whisk", "R1_ingredient_disjoint", "PROCESS"),
                   (0, "bowl", "R1_ingredient_disjoint", "UTENSIL"),
                   (1, "finely", "R2_state_vocab", "O"),
                   (2, "mash", "R3_process_vocab", "O")}
    s = summarize(v, 3)
    assert s["n_violations"] == 4 and s["n_high_conf_violations"] == 2  # 0.95 and 0.97
    fixed = repair_tags(sents, [[t for t, _ in r] for r in tagged], v)
    assert fixed[0] == ["B-PROCESS", "B-UTENSIL", "B-INGREDIENT"]
    assert fixed[1][0] == "O" and fixed[2] == ["O", "O"]


@pytest.mark.requires_local_data
def test_clean_and_ambiguous_not_flagged():
    sents = [["chopped", "egg"], ["cream"]]
    tagged = _tagged([[("B-STATE", 0.9), ("B-INGREDIENT", 0.9)], [("B-INGREDIENT", 0.9)]])
    voc = {**VOC, "process": VOC["process"] | {"cream"}}  # ambiguous: ingredient AND process
    assert detect_violations(sents, tagged, voc) == []


@pytest.mark.requires_local_data
def test_multiword_span_repaired_as_one_span():
    sents = [["chop", "bowl", "x"]]
    voc = {**VOC, "utensil": {"chop bowl"}}
    tagged = _tagged([[("B-INGREDIENT", 0.9), ("I-INGREDIENT", 0.9), ("O", 1.0)]])
    v = detect_violations(sents, tagged, voc)
    assert len(v) == 1 and (v[0].start, v[0].end) == (0, 2)
    assert repair_tags(sents, [["B-INGREDIENT", "I-INGREDIENT", "O"]], v)[0] == ["B-UTENSIL", "I-UTENSIL", "O"]
