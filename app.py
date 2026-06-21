"""InterviewLens - minimal clickable UI.

    streamlit run app.py

Uses semantic (sentence-transformers) embeddings. Set OPENAI_API_KEY to enable
LLM theme synthesis.
"""
import os

import streamlit as st

from interviewlens.env import load_dotenv
load_dotenv()

from interviewlens.chunking import speaker_aware_chunks
from interviewlens.embedders import build_embedder
from interviewlens.index import VectorIndex
from interviewlens.ingest import load_interviews
from interviewlens.search import run_search

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "interviews")


@st.cache_resource(show_spinner=False)
def build():
    interviews = load_interviews(DATA_DIR)
    chunks = speaker_aware_chunks(interviews)
    embedder = build_embedder()
    index = VectorIndex().build(chunks, embedder)
    return interviews, index, embedder


st.set_page_config(page_title="InterviewLens", layout="centered")
st.title("InterviewLens")
st.caption("Semantic search over customer interviews — citation-first, participant-aware.")

with st.sidebar:
    st.header("Settings")
    participant_only = st.toggle("Participant voice only", value=True,
                                 help="Filter out the moderator's turns.")
    k = st.slider("Results", 1, 10, 5)
    has_key = bool(os.environ.get("OPENAI_API_KEY"))
    st.divider()
    st.write("LLM synthesis:", "enabled ✅" if has_key else "set OPENAI_API_KEY")

interviews, index, embedder = build()
st.caption(f"{len(interviews)} interviews indexed.")

examples = [
    "Where did users get frustrated with onboarding?",
    "What concerns came up about pricing?",
    "What integrations are people asking for?",
    "What do users love most?",
]
cols = st.columns(len(examples))
clicked = None
for col, ex in zip(cols, examples):
    if col.button(ex, use_container_width=True):
        clicked = ex

query = st.text_input("Ask a research question", value=clicked or "")

if query:
    llm = None
    if has_key:
        from interviewlens import llm as _llm
        llm = _llm

    hits, spec = run_search(
        query, index, embedder, k=k,
        participant_only=participant_only, llm=llm,
    )

    st.subheader("Quotes")
    for i, h in enumerate(hits, 1):
        with st.container(border=True):
            st.markdown(f"**{i}. {h.citation()}**  ·  score {h.score:.3f}")
            st.write(f"> {h.chunk.text}")
            if h.question:
                st.caption(f"asked: {h.question}")

    if has_key:
        if st.button("Synthesize themes with citations"):
            with st.spinner("Synthesizing…"):
                summary, invalid = llm.synthesize_themes(query, hits)
            st.subheader("Themes")
            st.markdown(summary)
            if invalid:
                st.error(f"Synthesis cited evidence not provided: {invalid}")
