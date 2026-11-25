# Architecture

FoodoBERT has two tracks that meet in one pipeline. The model track adapts a language model to recipes. The knowledge track builds a structured map of recipe facts. The pipeline reads a recipe, pulls out the food terms with the model, and stores them as facts that the knowledge track can check.

![FoodoBERT overview](images/architecture_overview.png)

## Parts of the system

| Part | What it does | Code |
|---|---|---|
| Data and labels | Cleans Recipe2M+ recipes, builds training text and entity labels | `src/data`, `src/corpus`, `src/extraction` |
| FoodoBERT-v1 | BERT further trained on recipe text so it knows cooking vocabulary | `src/training`, `src/tokenization` |
| Evaluation | Compares FoodoBERT-v1 with BERT, RecipeBERT and CookBERT | `src/evaluation`, `evaluation/` |
| Ontology | A formal list of food concepts and the rules between them | `ontology/` |
| Knowledge graph | Recipe facts stored as triples that follow the ontology | `src/kg`, `knowledge_graph/` |
| Pipeline and API | Turns recipe text into triples; serves `/extract`, `/substitute`, `/retrieve` | `src/pipeline`, `src/linking`, `src/serving` |

## From recipe text to knowledge graph

![Forward pipeline](images/forward_pipeline.png)

1. The NER head labels each word as an ingredient, process, state or utensil.
2. The labels are normalised and turned into RDF triples.
3. The triples are linked to the knowledge graph, USDA food entries and process vocabularies.
4. The reasoner and SHACL shapes check the result against the ontology rules.

## Terms in one line each

- **BERT**: a language model that learns by predicting hidden words in text.
- **Domain-adapted**: trained further on one subject (here recipes) so it handles that subject better.
- **Masked-word task**: hide a word in a sentence and ask the model to guess it.
- **Perplexity**: how surprised the model is by text; lower is better.
- **NER (named entity recognition)**: finding and labelling food terms in a sentence.
- **Micro F1**: one score, between 0 and 1, that combines how many true terms were found and how many found terms were right.
- **Silver and gold labels**: silver labels come from automatic rules; gold labels are a smaller, more careful set (here annotated by an LLM, not by humans).
- **Zero-shot retrieval**: finding the matching recipe part (for example steps for a title) without any task-specific training.
- **MRR (mean reciprocal rank)**: the average of 1 divided by the rank of the correct answer; higher is better.
- **Contrastive training**: training that pulls matching pairs together and pushes others apart.
- **Ontology**: a formal vocabulary of concepts (such as Ingredient or Process) and how they relate.
- **OWL**: the standard file format for writing an ontology.
- **Reasoner (HermiT)**: a program that checks an ontology for contradictions and infers implied facts.
- **Competency question (CQ)**: a question the knowledge graph must be able to answer; each one is a test.
- **SHACL**: a set of rules that checks whether graph data has the right shape.
- **RDF triple**: one fact written as subject, predicate, object, such as (recipe, hasIngredient, garlic).
- **Knowledge graph (KG)**: many triples joined together into a network of facts.
- **Knowledge-graph embeddings (RotatE, ComplEx)**: number vectors for graph items, used to predict missing links or find similar foods.
- **Neuro-symbolic loop**: the model's predictions are checked by ontology rules, and the results feed back into training.
- **Ablation**: removing or changing one part to see what it contributed.

## What the results show

- FoodoBERT-v1 wins at its own masked-word task (80.25% accuracy, perplexity 2.20) and at zero-shot retrieval (title to steps MRR 0.106, against 0.062 RecipeBERT, 0.036 CookBERT and 0.018 BERT).
- On NER the four models tie within about 0.005 micro F1 (0.612 to 0.617).
- Contrastive, order-aware, grounding and salience training did not carry over to downstream tasks.
- The ontology is consistent under HermiT, answers 37 of 37 competency questions, and SHACL catches 4 of 4 injected errors.
- The KG has 3,385,055 triples from a 20K-recipe sample. The neuro-symbolic loop reaches gold F1 0.6435 against 0.6297 for the plain loop (3 seeds).
- The API answers in a median of 19 ms for extract and 25 ms for retrieve.

Limits: the gold NER set is LLM-annotated and not human verified, model comparisons use a single seed, and a same-condition controlled comparison is future work. See the [model card](../MODEL_CARD.md) and [report](../report/FoodoBERT_BTP_Report.pdf).

## Results figures

![Retrieval](images/retrieval_results.png)
![Masked-word results](images/masked_word_results.png)
![NER by entity](images/ner_entity_results.png)
![Feedback loop](images/neurosymbolic_loop.png)

## Reproduce the checks

```bash
make setup && source .venv/bin/activate
make test
make kg-check      # needs Java; runs on the sample KG
```
