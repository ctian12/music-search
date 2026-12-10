"""Minimal web interface. Run from the repo root: streamlit run app.py"""
import sys
from pathlib import Path
from urllib.parse import quote

import streamlit as st

sys.path.insert(0, "src")
from musicsearch.systems import build_systems  # noqa: E402

EXAMPLES = [
    "a brooding piano piece that builds slowly",
    "joyful orchestral music with a triumphant finale",
    "sparse minimalist music with repeating patterns",
    "dramatic choral work about death and mourning",
]

st.set_page_config(page_title="Classical music search", page_icon="🎼")


@st.cache_resource(show_spinner="Loading corpus and models (the first run takes a couple of minutes)...")
def load():
    return build_systems()


def first_paragraph(text: str, limit: int = 350) -> str:
    para = next((p.strip() for p in text.split("\n") if len(p.strip()) > 80), text[:limit])
    return para if len(para) <= limit else para[:limit].rsplit(" ", 1)[0] + "..."


st.title("Classical music search")
st.caption("Describe the music you want in plain language. Results come from the text of Wikipedia articles only.")

if not Path("data/corpus.jsonl").exists():
    st.error("data/corpus.jsonl not found. Run `python build_corpus.py` first, from the repo root.")
    st.stop()

docs, systems = load()

if "query" not in st.session_state:
    st.session_state.query = ""
cols = st.columns(len(EXAMPLES))
for col, example in zip(cols, EXAMPLES):
    if col.button(example, use_container_width=True):
        st.session_state.query = example

query = st.text_input("Query", key="query", placeholder="e.g. a brooding piano piece that builds slowly")
left, right = st.columns([2, 1])
default = list(systems).index("hybrid") if "hybrid" in systems else 0
method = left.selectbox("Method", list(systems), index=default)
k = right.slider("Results", 5, 20, 10)
show_passage = st.checkbox("Show the best-matching passage", value=True,
                           disabled="dense" not in systems,
                           help="The passage of each article closest in meaning to your query (from the dense model).")

def show_result(rank, i, score, query=None):
    doc = docs[i]
    url = "https://en.wikipedia.org/wiki/" + quote(doc["title"].replace(" ", "_"))
    st.markdown(f"**{rank}. [{doc['title']}]({url})** &nbsp; `{score:.3f}`")
    if query and show_passage and "dense" in systems:
        passage = systems["dense"].best_passage(query, i)
        st.caption("Best match: ..." + (passage if len(passage) <= 450 else passage[:450].rsplit(" ", 1)[0] + "...").replace("\n", " "))
    else:
        st.caption(first_paragraph(doc["text"]))
    if "dense" in systems and st.button("More like this", key=f"like{rank}_{i}"):
        st.session_state.similar = i
        st.rerun()


if st.session_state.get("similar") is not None and "dense" in systems:
    base = st.session_state.similar
    st.subheader(f"Works similar to {docs[base]['title']}")
    if st.button("Back to search results"):
        st.session_state.similar = None
        st.rerun()
    for rank, (i, score) in enumerate(systems["dense"].similar(base, k), 1):
        show_result(rank, i, score)
elif query.strip():
    for rank, (i, score) in enumerate(systems[method].search(query, k), 1):
        show_result(rank, i, score, query)

st.divider()
st.caption("Text from Wikipedia, licensed CC BY-SA.")
