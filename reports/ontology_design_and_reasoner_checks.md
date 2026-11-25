# Week 11: Ontology report

## Delivered
- `ontology/ontology.owl` and `ontology.ttl`: FoodoBERT ontology (classes in `classes.md`, properties in `properties.md`).
- `ontology/shapes.ttl`: SHACL shapes for data validation.
- `ontology/mappings.sssom.tsv`: SSSOM mappings to external vocabularies (202 FoodOn exact mappings).
- `ontology/competency_questions.md`: 37 competency questions (CQs).
- `src/kg/reasoning.py`: HermiT consistency check.
- OOPS! scan (`reports/week11_oops_raw.xml`): no "Important" pitfalls.

## Caveats
- Provenance of uncertain facts uses RDF reification, not RDF-star. rdflib has no RDF-star support, so this was chosen for tooling reasons. It makes the graph larger (about 119K reified assertions in the 20K KG).
- Ingredient categories come from a rule-based lexicon, not a curated taxonomy. 17% of ingredients end up as `OtherFood`.
- Cuisine labels are weak heuristics (`src/extraction/cuisine.py`), unaudited.
- Dietary classes are rule-derived, so they inherit the lexicon's gaps.
- FoodOn mappings are exact matches only; no broader/narrower mappings were attempted.
