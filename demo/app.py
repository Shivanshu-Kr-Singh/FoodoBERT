"""FoodoBERT demo (Streamlit): extract recipe entities, substitute ingredients, retrieve recipes, explore the KG.

This lite version runs on Streamlit Community Cloud without torch. The FoodoBERT NER model is optional:
set FOODOBERT_NER_MODEL to a local model folder (or Hub id) and install torch and transformers.
Without it (or if it cannot be loaded) the app runs a rule-based fallback and says so.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from foodobert_demo import explore
from foodobert_demo.extractor import build_extractor
from foodobert_demo.graph_draw import build_graph, edge_table, to_pyvis_html
from foodobert_demo.kg_index import get_vectors, load_index
from foodobert_demo.linker import Linker, load_usda, load_vocab
from foodobert_demo.retrieve import retrieve
from foodobert_demo.substitute import substitute
from foodobert_demo.text import slug

DATA = Path(__file__).resolve().parent / "data"
MAX_LINES, MAX_CHARS = 40, 500
DIETS = ["none", "vegetarian", "vegan", "gluten_free"]
FALLBACK_BANNER = "Running the rule-based fallback; the FoodoBERT NER model is not loaded"

st.set_page_config(page_title="FoodoBERT", layout="wide")


# ----------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading the sample knowledge graph ...")
def load_resources() -> dict:
    t = time.time()
    ix = load_index()
    vectors = get_vectors(ix)
    linker = Linker(ix, load_vocab(), load_usda())
    return {"ix": ix, "vectors": vectors, "linker": linker, "seconds": time.time() - t}


@st.cache_resource(show_spinner="Loading the NER model ...")
def load_extractor(model_id: str | None):
    return build_extractor(model_id)


@st.cache_resource(show_spinner="Parsing the sample knowledge graph with rdflib ...")
def load_graph():
    return explore.load_rdf_graph()


@st.cache_data
def load_examples() -> list[dict]:
    return json.loads((DATA / "examples.json").read_text(encoding="utf-8"))


@st.cache_data
def load_ontology():
    return explore.ontology_tree()


def load_gold_metrics() -> dict | None:
    path = DATA / "gold_metrics.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        return None


res = load_resources()
ix, vectors, linker = res["ix"], res["vectors"], res["linker"]
MODEL_ID = os.environ.get("FOODOBERT_NER_MODEL") or None
extractor, status = load_extractor(MODEL_ID)
EXAMPLES = load_examples()


def show_banner() -> None:
    if status["mode"] == "model":
        st.success(f"FoodoBERT NER model loaded: {status['model_id']}")
    else:
        st.warning(FALLBACK_BANNER)
        reason = status["reason"]
        if reason and "not set" in reason:
            reason = ("The model needs PyTorch, which does not fit the free hosting. "
                      "See the About tab to run it locally.")
        if reason:
            st.caption(reason)


def embed_html(html: str, height: int = 620) -> None:
    """st.iframe on new Streamlit versions (components.v1.html is being removed), else components.html."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height, scrolling=True)


def display(key: str) -> str:
    return ix.name.get(key, key.replace("_", " "))


# ----------------------------------------------------------------------------- header
st.title("FoodoBERT")
st.caption("Recipe entity extraction, KG-constrained substitution, explainable retrieval and a small "
           "recipe knowledge graph. Demo on a 300-recipe sample.")
show_banner()

tab_extract, tab_sub, tab_ret, tab_explore, tab_about = st.tabs(
    ["Extract", "Substitute", "Retrieve", "Explore", "About"])


# ----------------------------------------------------------------------------- Extract
def _fill_example() -> None:
    ex = next((e for e in EXAMPLES if e["name"] == st.session_state["extract_example"]), None)
    if ex:
        st.session_state["extract_title"] = ex["title"]
        st.session_state["extract_ingredients"] = "\n".join(ex["ingredients"])
        st.session_state["extract_steps"] = "\n".join(ex["steps"])


def _lines(text: str) -> tuple[list[str], bool]:
    raw = [ln.strip() for ln in text.splitlines() if ln.strip()]
    cut = len(raw) > MAX_LINES or any(len(ln) > MAX_CHARS for ln in raw)
    return [ln[:MAX_CHARS] for ln in raw[:MAX_LINES]], cut


def _entity_table(result) -> pd.DataFrame:
    rows = []
    for e in result.entities:
        n = e.nutrients or {}
        rows.append({
            "text": e.text,
            "type": e.label,
            "confidence": "rule" if e.confidence is None else e.confidence,
            "normalized": e.normalized,
            "in sample KG": e.kg_linked,
            "in vocabulary": e.vocab_linked,
            "USDA description": e.usda_description or "",
            "kcal/100g": n.get("Energy"),
            "protein g/100g": n.get("Protein"),
            "fat g/100g": n.get("Fat"),
        })
    df = pd.DataFrame(rows)
    df["confidence"] = df["confidence"].astype(str)
    return df


with tab_extract:
    names = [e["name"] for e in EXAMPLES]
    if "extract_title" not in st.session_state:
        st.session_state["extract_title"] = EXAMPLES[0]["title"]
        st.session_state["extract_ingredients"] = "\n".join(EXAMPLES[0]["ingredients"])
        st.session_state["extract_steps"] = "\n".join(EXAMPLES[0]["steps"])
    st.selectbox("Example recipe", names, key="extract_example", on_change=_fill_example)
    st.text_input("Title", key="extract_title")
    c1, c2 = st.columns(2)
    c1.text_area("Ingredients (one per line)", key="extract_ingredients", height=260)
    c2.text_area("Steps (one per line)", key="extract_steps", height=260)
    st.caption(f"Input is limited to {MAX_LINES} lines per box and {MAX_CHARS} characters per line "
               "to keep the demo fast.")
    if st.button("Extract", key="extract_run", type="primary"):
        ing_lines, cut1 = _lines(st.session_state["extract_ingredients"])
        step_lines, cut2 = _lines(st.session_state["extract_steps"])
        title = st.session_state["extract_title"].strip()
        if not ing_lines and not step_lines:
            st.session_state.pop("extract_result", None)
            st.warning("Add at least one ingredient line or one step.")
        else:
            if cut1 or cut2:
                st.warning("Input was longer than the cap and has been shortened.")
            try:
                with st.spinner("Extracting ..."):
                    result = extractor.extract(title, ing_lines, step_lines, linker)
                nodes, edges = build_graph(result, title)
                try:
                    graph = ("html", to_pyvis_html(nodes, edges))
                except Exception:  # pyvis missing or failed: show the edges as a table instead
                    graph = ("table", edge_table(nodes, edges))
                st.session_state["extract_result"] = {"result": result, "graph": graph}
            except Exception as exc:
                st.session_state.pop("extract_result", None)
                st.error(f"Extraction failed: {type(exc).__name__}")

    out = st.session_state.get("extract_result")
    if out:
        result = out["result"]
        df = _entity_table(result)
        st.subheader("Entities")
        if result.mode == "rule":
            st.caption("Rule path: confidence is shown as 'rule' because no model scored these spans.")
        if df.empty:
            st.info("No entities were found.")
        else:
            st.dataframe(df, hide_index=True)
            g1, g2, g3, g4 = st.columns(4)
            for col, label, title in ((g1, "INGREDIENT", "Ingredients"), (g2, "PROCESS", "Processes"),
                                      (g3, "UTENSIL", "Tools"), (g4, "STATE", "States")):
                items = sorted({(e.normalized or e.text) for e in result.entities if e.label == label})
                col.markdown(f"**{title}**")
                col.write(", ".join(items) if items else "none")
        st.subheader("Recipe graph")
        kind, payload = out["graph"]
        st.caption("Orange recipe, green ingredients, blue-grey numbered steps joined by 'next', "
                   "red processes, purple tools.")
        if kind == "html":
            embed_html(payload)
        else:
            st.info("The graph viewer is not available here; the edges are listed instead.")
            st.dataframe(payload, hide_index=True)


# ----------------------------------------------------------------------------- Substitute
with tab_sub:
    st.write("Neighbours by ingredient co-occurrence in the sample KG, kept only if the KG says they have the "
             "same food category and every dietary label the original has (plus the one you pick).")
    keys = sorted(vectors, key=display)
    default = keys.index("onion") if "onion" in keys else 0
    s1, s2, s3 = st.columns([2, 2, 1])
    ing = s1.selectbox("Ingredient", keys, index=default, format_func=display, key="sub_ingredient")
    diet = s2.radio("Required diet", DIETS, horizontal=True, key="sub_diet")
    k = s3.slider("How many", 1, 20, 5, key="sub_k")
    result = substitute(ing, ix, vectors, k=k, required_diet=diet)
    st.caption(f"{display(ing)}: category {ix.category[ing]}; KG diet labels: "
               f"{', '.join(sorted(ix.diet[ing])) or 'none'}")
    if result.kept:
        st.dataframe(pd.DataFrame([{"substitute": c.name, "similarity": round(c.similarity, 3),
                                    "category": c.category} for c in result.kept]), hide_index=True)
    else:
        st.info("No neighbour passes the KG filter for this choice. Nothing is suggested instead.")
    with st.expander(f"Rejected nearest neighbours ({len(result.rejected)})"):
        if result.rejected:
            st.dataframe(pd.DataFrame([{"candidate": c.name, "similarity": round(c.similarity, 3),
                                        "reason": c.reason} for c in result.rejected]), hide_index=True)
        else:
            st.write("None.")


# ----------------------------------------------------------------------------- Retrieve
with tab_ret:
    st.write("Hybrid retrieval over the 300 sample recipes: KG overlap (ingredients 0.6, processes 0.2, diet 0.2) "
             "mixed with embedding similarity. Each hit says why it matched.")
    r1, r2 = st.columns(2)
    q_text = r1.text_input("Ingredients (comma separated)", "chicken, garlic", key="ret_ingredients")
    q_proc = r2.multiselect("Processes", sorted(ix.process_freq, key=lambda p: (-ix.process_freq[p], p)),
                            key="ret_processes")
    q_diet = r1.multiselect("Diet", ["vegetarian", "vegan", "gluten_free"], key="ret_diet")
    q_k = r2.slider("How many recipes", 1, 20, 5, key="ret_k")
    q_alpha = r2.slider("alpha (1 = KG only, 0 = embedding only)", 0.0, 1.0, 0.5, 0.05, key="ret_alpha")
    q_ing = [t.strip() for t in q_text.split(",") if t.strip()][:20]
    unknown = [t for t in q_ing if slug(t) not in ix.category]
    if unknown:
        st.caption("Not in the sample KG (ignored for overlap): " + ", ".join(unknown))
    if not (q_ing or q_proc or q_diet):
        st.info("Enter at least one ingredient, process or diet.")
    else:
        hits = retrieve(ix, vectors, q_ing, q_proc, q_diet, k=q_k, alpha=q_alpha)
        for h in hits:
            with st.container(border=True):
                st.markdown(f"**{h.title}**")
                st.caption(f"score {h.score:.3f} (KG {h.kg_score:.2f}, embedding {h.embedding_score:.2f})")
                st.write(h.explanation)


# ----------------------------------------------------------------------------- Explore
with tab_explore:
    lines, onto = load_ontology()
    with st.expander(f"Ontology class tree ({len(onto)} classes)"):
        st.code("\n".join(lines), language="text")
        st.dataframe(onto, hide_index=True)
    qname = st.selectbox("Query", list(explore.QUERIES), key="exp_query")
    st.code(explore.QUERIES[qname], language="sparql")
    if st.button("Run query", key="exp_run"):
        try:
            with st.spinner("Running ..."):
                st.session_state["explore_result"] = (qname, explore.run_query(load_graph(), qname))
        except Exception as exc:
            st.session_state.pop("explore_result", None)
            st.error(f"Query failed: {type(exc).__name__}")
    stored = st.session_state.get("explore_result")
    if stored:
        st.markdown(f"**Result: {stored[0]}** ({len(stored[1])} rows)")
        st.dataframe(stored[1], hide_index=True)


# ----------------------------------------------------------------------------- About
with tab_about:
    st.markdown("""
**FoodoBERT** turns recipe text into a knowledge graph and uses the graph for substitution and retrieval.
Author: Shivanshu Kumar Singh. Code is MIT licensed.

**Limits to keep in mind**
- The knowledge graph here is a 300-recipe sample, not the full 3.4M-triple graph.
- The NER head was trained on silver labels (automatic labels). It was scored on a gold set that an LLM annotated and that
  no human verified.
- Substitution enforces the KG's own labels (food category, dietary attributes). Those labels are rule-based, so an
  error in them passes straight through.
- Retrieval and substitution use ingredient co-occurrence vectors built from only these 300 recipes; rare
  ingredients have no vector and are not listed.
- Extract links ingredients only by exact normalised name (sample KG, a slim vocabulary of the top 5,000 terms
  plus the sample KG's names, and USDA for the 500 most frequent foods). It never guesses a fuzzy match.
""")
    st.subheader("NER model")
    gm = load_gold_metrics()
    if gm and "micro_f1" in gm:
        st.write(f"Gold micro F1 of the uploaded model ({gm.get('model', 'model')}, "
                 f"{gm.get('n_train', '?')} training sentences, {gm.get('epochs', '?')} epochs): "
                 f"**{gm['micro_f1']}**. This number belongs to the NER model, which is not loaded in this "
                 "online demo. It does not describe the rule-based fallback.")
        per = (gm.get("metrics") or {}).get("per_label")
        if per:
            st.dataframe(pd.DataFrame([{"label": k, "precision": v.get("precision"), "recall": v.get("recall"),
                                        "f1": v.get("f1"), "support": v.get("support")}
                                       for k, v in per.items()]), hide_index=True)
    else:
        st.write("Gold metrics: not available (no `data/gold_metrics.json` in this demo).")
    st.subheader("Rule-based fallback and how to enable the model")
    if status["mode"] == "model":
        st.write(f"The FoodoBERT NER model is loaded here ({status['model_id']}).")
    else:
        st.write("This online demo runs the rule-based extractor. It uses the ingredient parser, the cooking-process "
                 "vocabulary and word lists, so Extract shows confidence as 'rule'. The NER model needs torch, which "
                 "does not fit the memory of the free hosting.")
    st.markdown("To use the model locally, install the extra packages, point the app at a trained token-classification "
                "model folder (or a Hub model id) and start it:")
    st.code("pip install torch transformers\nFOODOBERT_NER_MODEL=/path/to/foodobert_v1_ner streamlit run app.py",
            language="bash")
    st.caption("If the model cannot be loaded, the app falls back to the rules and shows the reason in the banner.")
    st.subheader("Data licence")
    st.markdown("The sample KG and vocabularies derive from RecipeNLG (CC BY-NC-SA, research use). Only recipe titles "
                "and derived triples are shipped, no raw recipe text. USDA FoodData Central data is public domain. "
                "`data/vocab_slim.json` is a slim copy of the ingredient vocabulary (top 5,000 terms by recipe count "
                "plus the sample KG's names); see `data/DATA.md`.")
    st.subheader("Links")
    st.markdown("- Code: [github.com/Shivanshu-Kr-Singh/FoodoBERT](https://github.com/Shivanshu-Kr-Singh/FoodoBERT)\n- Report, slides, model card and datasheet: see the Documentation section of the [GitHub README](https://github.com/Shivanshu-Kr-Singh/FoodoBERT#documentation)")
    st.caption(f"Sample KG, vectors and linker loaded in {res['seconds']:.2f} s: {ix.n_recipes} recipes, "
               f"{len(ix.category)} ingredients, {len(vectors)} with vectors.")
