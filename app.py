from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from notebooklm_local.pipeline import NotebookSession

st.set_page_config(page_title="Local Notebook Assistant", page_icon="📓", layout="wide")
st.title("📓 Local NotebookLM-Style Assistant")
st.caption("Upload docs, ask grounded questions, and get source-linked answers locally.")

if "session" not in st.session_state:
    st.session_state.session = NotebookSession()

if "indexed" not in st.session_state:
    st.session_state.indexed = False

with st.sidebar:
    st.header("Index settings")
    chunk_size = st.slider("Chunk size", min_value=300, max_value=1800, value=900, step=100)
    overlap = st.slider("Chunk overlap", min_value=50, max_value=400, value=150, step=25)
    top_k = st.slider("Retrieved chunks", min_value=2, max_value=10, value=5)
    model = st.text_input("Ollama model", value="llama3.1:8b")

files = st.file_uploader(
    "Upload source files",
    type=["txt", "md", "markdown", "pdf", "docx"],
    accept_multiple_files=True,
)

if st.button("Index documents", type="primary", disabled=not files):
    paths: list[Path] = []
    for f in files:
        suffix = Path(f.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(f.getbuffer())
            paths.append(Path(tmp.name))

    total = st.session_state.session.index_files(paths, chunk_size=chunk_size, overlap=overlap)
    st.session_state.indexed = True
    st.success(f"Indexed {len(paths)} files into {total} searchable chunks.")

st.divider()
question = st.text_input("Ask a question about your documents")

if st.button("Ask", disabled=(not question or not st.session_state.indexed)):
    with st.spinner("Thinking..."):
        answer, citations = st.session_state.session.ask(question, model=model, top_k=top_k)

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Retrieved evidence")
    if not citations:
        st.info("No relevant chunks found.")
    else:
        for i, c in enumerate(citations, start=1):
            st.markdown(f"**[{i}] {c.source_name} • chunk {c.chunk_id} • score={c.score:.3f}**")
            st.write(c.text)
