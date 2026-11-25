"""Streamlit UI calling the FastAPI service. Run: streamlit run src/serving/app.py"""
import os

import httpx
import streamlit as st

API = os.environ.get("FOODOBERT_API", "http://127.0.0.1:8000")
st.title("FoodoBERT demo")


def call(path: str, payload: dict):
    try:
        r = httpx.post(f"{API}{path}", json=payload, timeout=120)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as e:
        st.error(f"API error: {e}")
        return None


def split(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


tab1, tab2, tab3 = st.tabs(["Extract", "Substitute", "Retrieve"])
with tab1:
    text = st.text_area("Recipe text", "Chop the onion and saute in olive oil with garlic.")
    if st.button("Extract") and (r := call("/extract", {"text": text})):
        st.dataframe([{k: e[k] for k in ("text", "label", "confidence", "normalized", "kg_linked")}
                      for e in r["entities"]])
with tab2:
    ing = st.text_input("Ingredient", "butter")
    k = st.slider("Candidates", 1, 20, 5, key="sk")
    if st.button("Substitute") and (r := call("/substitute", {"ingredient": ing, "k": k})):
        st.dataframe(r["substitutes"])
with tab3:
    ings = st.text_input("Ingredients (comma separated)", "chicken, garlic, lemon")
    procs = st.text_input("Processes (optional)", "")
    diet = st.text_input("Diet (optional, e.g. vegan)", "")
    kk = st.slider("Results", 1, 20, 5, key="rk")
    if st.button("Retrieve") and (r := call("/retrieve", {
            "ingredients": split(ings), "processes": split(procs), "diet": split(diet), "k": kk})):
        for h in r["hits"]:
            st.markdown(f"**{h['title']}** (score {h['score']:.3f})  \n{h['explanation']}")
