# knowledge_graph/graph

Reserved for generated graph exports (gitignored except this note).
The graph itself is in `knowledge_graph/triples/` as N-Triples (`kg.nt` 3K recipes, `kg_20k.nt` 20K recipes, both gitignored). Rebuild with `python -m src.kg.build_kg --n 20000 --out knowledge_graph/triples/kg_20k.nt`.
Provenance of uncertain facts: `knowledge_graph/provenance.ttl`. No triple store is used; queries run through rdflib.
