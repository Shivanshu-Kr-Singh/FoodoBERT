"""Forward pipeline (Week 13a): raw recipe text -> NER -> normalize -> link -> small RDF graph.

Public entry point: :func:`run_forward`. The NER model is injected as a callable
``ner(list[list[str]]) -> list[list[(tag, confidence)]]`` so tests and the API can
stub it; :func:`load_ner` builds the real one from a saved token-classification model.

Graph shape (reuses the Week 12 vocabulary):
    fo:recipe_<id> fo:containsIngredient fo:ing_<slug>
    fo:step_<id>_<j> fo:usesProcess fo:proc_<slug> / fo:usesUtensil fo:utensil_<slug>
    each such assertion is reified: rdf:Statement + fo:confidence + prov:wasGeneratedBy
    linked ingredients carry skos:closeMatch to the USDA FDC page.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from rdflib import RDF, RDFS, XSD, Graph, Literal, Namespace, URIRef

from src.kg.build_kg import PROCESS_SURFACE, normalize_name
from src.kg.ontology import FO, slug

ROOT = Path(__file__).resolve().parents[2]
KG_PATH = ROOT / "knowledge_graph/triples/kg.nt"
PROV = Namespace("http://www.w3.org/ns/prov#")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")
FDC = "https://fdc.nal.usda.gov/fdc-app.html#/food-details/{}/nutrients"
ACTIVITY = FO["run_forward_ner_v1"]

NerFn = Callable[[list[list[str]]], list[list[tuple[str, float]]]]
_TOKEN_RE = re.compile(r"\w+(?:[-']\w+)*|[^\w\s]")


@dataclass
class Entity:
    text: str
    label: str            # INGREDIENT | PROCESS | STATE | UTENSIL
    confidence: float     # mean softmax probability of the span's tokens
    sentence: int         # index in the combined sentence list
    source: str           # "ingredients" | "instructions" | "text"
    normalized: str = ""
    kg_iri: str | None = None
    kg_linked: bool = False
    usda_fdc_id: str | None = None
    usda_description: str | None = None
    usda_score: float = 0.0


@dataclass
class ForwardResult:
    recipe_id: str
    entities: list[Entity] = field(default_factory=list)
    graph: Graph = field(default_factory=Graph)
    sentences: list[list[str]] = field(default_factory=list)

    def ingredient_names(self, source: str | None = None) -> set[str]:
        return {e.normalized for e in self.entities
                if e.label == "INGREDIENT" and e.normalized and (source is None or e.source == source)}


# ---------------------------------------------------------------- tokenizing / decoding
def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def split_text(text: str) -> list[str]:
    """Split free recipe text into sentences (newline, then sentence-final punctuation)."""
    out: list[str] = []
    for line in text.splitlines():
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
    return out


def decode_spans(tokens: Sequence[str], tagged: Sequence[tuple[str, float]]) -> list[tuple[str, int, int, float]]:
    """BIO2 -> (label, start, end_exclusive, mean confidence). A stray I- starts a span."""
    spans, cur = [], None
    for i, (tag, p) in enumerate(tagged):
        if tag == "O":
            if cur:
                spans.append(cur)
            cur = None
            continue
        bio, lab = tag.split("-", 1)
        if bio == "B" or cur is None or cur[0] != lab:
            if cur:
                spans.append(cur)
            cur = [lab, i, i + 1, [p]]
        else:
            cur[2] = i + 1
            cur[3].append(p)
    if cur:
        spans.append(cur)
    return [(lab, s, e, sum(ps) / len(ps)) for lab, s, e, ps in spans]


# ---------------------------------------------------------------- NER model wrapper
def load_ner(model_dir: str | Path, device: str = "cpu", batch_size: int = 32,
             max_length: int = 128) -> NerFn:
    """Load a saved token-classification model; returns a callable giving (tag, prob) per token."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    model_dir = Path(model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).to(device).eval()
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
                    seen.add(wid)  # first sub-word carries the word's label (as in training)
                    p, k = probs[i, j].max(-1)
                    out[wid] = (id2label[int(k)], float(p))
                results.append(out)
        return results

    return ner


# ---------------------------------------------------------------- linking resources (lazy, cached)
_KG_ING: set[str] | None = None
_USDA_FOODS: list[dict] | None = None
_USDA_CACHE: dict[str, tuple[dict | None, float]] = {}


def kg_ingredients(path: Path = KG_PATH) -> set[str]:
    """Canonical ingredient names in kg.nt (streamed line scan, no rdflib load)."""
    global _KG_ING
    if _KG_ING is None:
        key = f"<{FO}canonicalName> "
        names: set[str] = set()
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if key in line:
                    m = re.search(r'"(.*)" \.$', line.rstrip("\n"))
                    if m:
                        names.add(m.group(1))
        _KG_ING = names
    return _KG_ING


def usda_link(name: str) -> tuple[dict | None, float]:
    global _USDA_FOODS
    if name not in _USDA_CACHE:
        from src.linking import usda
        if _USDA_FOODS is None:
            _USDA_FOODS = usda.load_foods()
        food, score, _ = usda.link(name, _USDA_FOODS)
        _USDA_CACHE[name] = (food, score)
    return _USDA_CACHE[name]


# ---------------------------------------------------------------- graph
def _reify(g: Graph, n: int, s, p, o, conf: float) -> int:
    b = FO[f"assertion_{n}"]
    g.add((b, RDF.type, RDF.Statement))
    g.add((b, RDF.subject, s))
    g.add((b, RDF.predicate, p))
    g.add((b, RDF.object, o))
    g.add((b, FO["confidence"], Literal(round(conf, 4), datatype=XSD.decimal)))
    g.add((b, PROV.wasGeneratedBy, ACTIVITY))
    return n + 1


def _populate(res: ForwardResult) -> None:
    g = res.graph
    g.bind("fo", FO)
    g.bind("prov", PROV)
    g.bind("skos", SKOS)
    recipe_n = FO[f"recipe_{slug(res.recipe_id)}"]
    g.add((recipe_n, RDF.type, FO["Recipe"]))
    n = 0
    seen: set[tuple] = set()
    for e in res.entities:
        if e.label == "INGREDIENT" and e.normalized:
            ing_n = URIRef(e.kg_iri) if e.kg_iri else FO["ing_" + slug(e.normalized)]
            key = ("ing", ing_n)
            if key in seen:
                continue
            seen.add(key)
            g.add((ing_n, RDF.type, FO["Ingredient"]))
            g.add((ing_n, FO["canonicalName"], Literal(e.normalized)))
            g.add((ing_n, RDFS.label, Literal(e.normalized)))
            # reified specification, as the ontology requires (Recipe -hasIngredient-> Spec -refersToIngredient-> Ingredient)
            spec_n = FO[f"spec_{slug(res.recipe_id)}_{slug(e.normalized)}"]
            g.add((spec_n, RDF.type, FO["IngredientSpecification"]))
            g.add((recipe_n, FO["hasIngredient"], spec_n))
            g.add((spec_n, FO["refersToIngredient"], ing_n))
            g.add((recipe_n, FO["containsIngredient"], ing_n))
            n = _reify(g, n, recipe_n, FO["containsIngredient"], ing_n, e.confidence)
            if e.usda_fdc_id:
                g.add((ing_n, SKOS.closeMatch, URIRef(FDC.format(e.usda_fdc_id))))
        elif e.label in ("PROCESS", "UTENSIL") and e.normalized:
            step_n = FO[f"step_{slug(res.recipe_id)}_{e.sentence}"]
            if e.label == "PROCESS":
                pred, obj_n = FO["usesProcess"], FO["proc_" + slug(e.normalized)]
            else:
                pred, obj_n = FO["usesUtensil"], FO["utensil_" + slug(e.normalized)]
            if (pred, step_n, obj_n) in seen:
                continue
            seen.add((pred, step_n, obj_n))
            g.add((recipe_n, FO["hasStep"], step_n))
            g.add((step_n, RDF.type, FO["CookingStep"]))
            g.add((step_n, FO["stepIndex"], Literal(e.sentence, datatype=XSD.integer)))
            g.add((step_n, pred, obj_n))
            g.add((obj_n, RDF.type, FO["CookingProcess" if e.label == "PROCESS" else "Utensil"]))
            n = _reify(g, n, step_n, pred, obj_n, e.confidence)


# ---------------------------------------------------------------- public API
def run_forward(
    text: str | None = None,
    *,
    ingredients: Sequence[str] | None = None,
    instructions: Sequence[str] | None = None,
    recipe_id: str = "adhoc",
    ner: NerFn,
    link_usda: bool = True,
) -> ForwardResult:
    """Run NER -> normalize -> link -> graph on one recipe.

    Give either free ``text`` or ``ingredients`` / ``instructions`` lists. ``ner`` maps
    token lists to per-token (BIO tag, probability); see :func:`load_ner`.
    Returns entities (with confidence, normalized name, KG IRI, USDA match) and an
    rdflib Graph with reified confidences.
    """
    units: list[tuple[str, str]] = []
    if text:
        units += [(s, "text") for s in split_text(text)]
    units += [(s, "ingredients") for s in (ingredients or []) if s and s.strip()]
    units += [(s, "instructions") for s in (instructions or []) if s and s.strip()]
    sents = [tokenize(s) for s, _ in units]
    res = ForwardResult(recipe_id=str(recipe_id), sentences=sents)
    if not units:
        return res
    kg_names = kg_ingredients()
    for idx, ((_, source), toks, tagged) in enumerate(zip(units, sents, ner(sents))):
        for lab, s, e, conf in decode_spans(toks, tagged):
            surface = " ".join(toks[s:e])
            ent = Entity(text=surface, label=lab, confidence=round(conf, 4), sentence=idx, source=source)
            if lab == "INGREDIENT":
                ent.normalized = normalize_name(surface)
                if ent.normalized:
                    ent.kg_iri = str(FO["ing_" + slug(ent.normalized)])
                    ent.kg_linked = ent.normalized in kg_names
                    if link_usda:
                        food, score = usda_link(ent.normalized)
                        if food:
                            ent.usda_fdc_id, ent.usda_description = food["fdc_id"], food["desc"]
                            ent.usda_score = score
            elif lab == "PROCESS":
                canon = PROCESS_SURFACE.get(surface.lower())
                if canon:  # unknown surface forms are kept as entities but not linked
                    ent.normalized, ent.kg_linked = canon, True
                    ent.kg_iri = str(FO["proc_" + slug(canon)])
            elif lab == "UTENSIL":
                ent.normalized = surface.lower()
                ent.kg_iri = str(FO["utensil_" + slug(ent.normalized)])
            res.entities.append(ent)
    _populate(res)
    return res
