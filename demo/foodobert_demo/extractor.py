"""Entity extraction from recipe text: the FoodoBERT NER model, or a rule-based fallback.

Both back ends return the same ``Entity`` records. The rule back end never invents a
confidence: ``confidence`` is ``None`` there and the UI shows "rule".
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .ingredient_parser import parse_ingredient
from .linker import Linker
from .resources import PROC_RE, PROCESS_SURFACE, STATE_RE, UTENSIL_RE
from .text import decode_spans, normalize_name, tokenize

NerFn = Callable[[list[list[str]]], list[list[tuple[str, float]]]]


@dataclass
class Entity:
    text: str
    label: str                    # INGREDIENT | PROCESS | STATE | UTENSIL
    confidence: float | None      # mean softmax probability of the span; None on the rule path
    sentence: int                 # index of the line within its source
    source: str                   # "ingredients" | "steps"
    normalized: str = ""
    kg_linked: bool = False
    vocab_linked: bool = False
    usda_fdc_id: str | None = None
    usda_description: str | None = None
    nutrients: dict | None = None


@dataclass
class ExtractionResult:
    title: str
    mode: str                     # "model" | "rule"
    entities: list[Entity] = field(default_factory=list)
    ingredient_lines: list[str] = field(default_factory=list)
    step_lines: list[str] = field(default_factory=list)


def _link(ent: Entity, linker: Linker | None) -> None:
    if linker is None:
        return
    if ent.label == "INGREDIENT" and ent.normalized:
        info = linker.link_ingredient(ent.normalized)
        ent.kg_linked, ent.vocab_linked = info["kg_linked"], info["vocab_linked"]
        if info["usda"]:
            ent.usda_fdc_id = info["usda"]["fdc_id"]
            ent.usda_description = info["usda"]["description"]
            ent.nutrients = info["usda"]["per100g"]
    elif ent.label == "PROCESS" and ent.normalized:
        ent.kg_linked = linker.link_process(ent.normalized)


class RuleExtractor:
    mode = "rule"

    def extract(self, title: str, ingredients: Sequence[str], steps: Sequence[str],
                linker: Linker | None = None) -> ExtractionResult:
        res = ExtractionResult(title=title, mode=self.mode, ingredient_lines=list(ingredients),
                               step_lines=list(steps))
        for i, line in enumerate(ingredients):
            parsed = parse_ingredient(line)
            name = normalize_name(parsed.get("name") or "")
            if name:
                res.entities.append(Entity(parsed["name"], "INGREDIENT", None, i, "ingredients", name))
            state = parsed.get("state")
            if state:
                for st in str(state).split(","):
                    if st.strip():
                        res.entities.append(Entity(st.strip(), "STATE", None, i, "ingredients", st.strip().lower()))
        for j, step in enumerate(steps):
            low = step.lower()
            for m in PROC_RE.finditer(low):
                res.entities.append(Entity(m.group(1), "PROCESS", None, j, "steps", PROCESS_SURFACE[m.group(1)]))
            for m in UTENSIL_RE.finditer(low):
                res.entities.append(Entity(m.group(1), "UTENSIL", None, j, "steps", m.group(1)))
            for m in STATE_RE.finditer(low):
                res.entities.append(Entity(m.group(1), "STATE", None, j, "steps", m.group(1)))
        for e in res.entities:
            _link(e, linker)
        return res


class ModelExtractor:
    mode = "model"

    def __init__(self, ner: NerFn):
        self.ner = ner

    def extract(self, title: str, ingredients: Sequence[str], steps: Sequence[str],
                linker: Linker | None = None) -> ExtractionResult:
        res = ExtractionResult(title=title, mode=self.mode, ingredient_lines=list(ingredients),
                               step_lines=list(steps))
        units = [("ingredients", i, s) for i, s in enumerate(ingredients)] + \
                [("steps", j, s) for j, s in enumerate(steps)]
        sents = [tokenize(s) for _, _, s in units]
        if not units:
            return res
        for (source, idx, _), toks, tagged in zip(units, sents, self.ner(sents)):
            for lab, s, e, conf in decode_spans(toks, tagged):
                surface = " ".join(toks[s:e])
                ent = Entity(surface, lab, round(conf, 4), idx, source)
                if lab == "INGREDIENT":
                    ent.normalized = normalize_name(surface)
                elif lab == "PROCESS":
                    ent.normalized = PROCESS_SURFACE.get(surface.lower(), "")
                else:
                    ent.normalized = surface.lower()
                _link(ent, linker)
                res.entities.append(ent)
        return res


def load_ner(model_id: str, device: str = "cpu", batch_size: int = 32, max_length: int = 128) -> NerFn:
    """Load a token-classification model (Hub repo id or local folder) as a callable."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForTokenClassification.from_pretrained(model_id).to(device).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}

    def ner(batch_tokens: list[list[str]]) -> list[list[tuple[str, float]]]:
        results: list[list[tuple[str, float]]] = []
        for start in range(0, len(batch_tokens), batch_size):
            chunk = [t if t else ["."] for t in batch_tokens[start:start + batch_size]]
            enc = tok(chunk, is_split_into_words=True, truncation=True, max_length=max_length,
                      padding=True, return_tensors="pt")
            with torch.no_grad():
                probs = model(**{k: v.to(device) for k, v in enc.items()}).logits.softmax(-1).cpu()
            for i, toks in enumerate(batch_tokens[start:start + batch_size]):
                out = [("O", 1.0)] * len(toks)
                seen: set[int] = set()
                for j, wid in enumerate(enc.word_ids(batch_index=i)):
                    if wid is None or wid in seen or wid >= len(toks):
                        continue
                    seen.add(wid)  # the first sub-word carries the word's label (as in training)
                    p, k = probs[i, j].max(-1)
                    out[wid] = (id2label[int(k)], float(p))
                results.append(out)
        return results

    ner([["Chop", "the", "onion"]])  # smoke test: fails here, not on the first user click
    return ner


def build_extractor(model_id: str | None) -> tuple[RuleExtractor | ModelExtractor, dict]:
    """Return (extractor, status). Any load problem gives the rule extractor and a short reason."""
    if not model_id:
        return RuleExtractor(), {"mode": "rule", "model_id": None,
                                 "reason": "FOODOBERT_NER_MODEL is not set"}
    try:
        return ModelExtractor(load_ner(model_id)), {"mode": "model", "model_id": model_id, "reason": ""}
    except Exception as exc:  # ImportError, OSError, network, truncated weights, ...
        msg = (str(exc).strip().splitlines() or [""])[0][:200]
        return RuleExtractor(), {"mode": "rule", "model_id": model_id,
                                 "reason": f"model could not be loaded ({type(exc).__name__}: {msg})"}
