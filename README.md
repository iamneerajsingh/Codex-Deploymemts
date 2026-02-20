# Codex-Deploymemts

## Local NotebookLM-Style App

This repository now includes a **local-first research assistant** similar to NotebookLM.

### What it does
- Upload `.txt`, `.md`, `.pdf`, and `.docx` files.
- Splits documents into overlapping chunks.
- Builds a local TF-IDF retrieval index.
- Answers questions with source-grounded context and citations.
- Uses **Ollama** if available (`http://localhost:11434`) for generated answers.
- Falls back to an extractive answer when Ollama is not running.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the URL from Streamlit (usually `http://localhost:8501`).

## Recommended local LLM setup (optional, for generative answers)

1. Install Ollama: https://ollama.com/download
2. Pull a model (example):

```bash
ollama pull llama3.1:8b
```

3. Keep Ollama running and set model name in the app sidebar.

## Run tests

```bash
pytest
```

## Project structure

- `app.py`: Streamlit user interface.
- `notebooklm_local/ingest.py`: File parsing and chunking.
- `notebooklm_local/vector_store.py`: Retrieval index/search.
- `notebooklm_local/llm.py`: Prompting + Ollama/fallback answers.
- `notebooklm_local/pipeline.py`: End-to-end indexing + ask flow.
- `tests/test_pipeline.py`: Basic behavior tests.
