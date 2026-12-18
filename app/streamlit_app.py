"""Phase 2 chat: `uv run streamlit run app/streamlit_app.py` (after `uv sync --all-extras`).

Every question runs the retrieve-then-generate graph, so each one is also a trace in
LangSmith. The answer shows its cited docs, and the expander shows every retrieved
chunk with its score.
"""

from __future__ import annotations

from typing import Any

import streamlit as st
from dotenv import find_dotenv, load_dotenv

from mops_copilot.rag.pipeline import build_pipeline
from mops_copilot.rag.settings import load_rag_settings

load_dotenv(find_dotenv(usecwd=True))
st.set_page_config(page_title="Marketing ops copilot", page_icon="📊")


@st.cache_resource
def pipeline() -> Any:
    return build_pipeline(load_rag_settings())


def show_sources(result: dict[str, Any]) -> None:
    if result.get("citations"):
        st.caption("Cited: " + ", ".join(f"`{c}`" for c in result["citations"]))
    hits = result.get("hits", [])
    with st.expander(f"Retrieved chunks ({len(hits)})"):
        for h in hits:
            cited = " · cited" if h["doc_id"] in result.get("citations", []) else ""
            st.markdown(f"**{h['chunk_id']}** · {h['title']} · score {h['score']:.3f}{cited}")
            st.text(h["text"])


st.title("Marketing ops copilot")
settings = load_rag_settings()
st.caption(
    f"Answers from the Halvard Analytics docs only · {settings.embed_model} · "
    f"top {settings.top_k} · min score {settings.min_score}"
    + (f" · reranked by {settings.rerank_model}" if settings.rerank else "")
)

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["result"]["answer"])
        show_sources(turn["result"])

if question := st.chat_input("Ask about campaigns, playbooks, post-mortems or meetings"):
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"), st.spinner("Searching the docs..."):
        result = pipeline().invoke({"question": question})
        st.write(result["answer"])
        show_sources(result)
    st.session_state.history.append({"question": question, "result": result})
