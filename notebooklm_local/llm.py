from __future__ import annotations

from typing import List

from .vector_store import RetrievedChunk


def build_prompt(question: str, context_chunks: List[RetrievedChunk]) -> str:
    context = "\n\n".join(
        f"[{i + 1}] {c.source_name} (chunk {c.chunk_id})\n{c.text}" for i, c in enumerate(context_chunks)
    )
    return (
        "You are a research assistant. Answer using only the provided context. "
        "If unsure, say you don't know. Include citations like [1], [2].\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def ask_ollama(prompt: str, model: str = "llama3.1:8b", timeout: int = 120) -> str | None:
    url = "http://localhost:11434/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": False}
    try:
        import requests

        response = requests.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        return data.get("response")
    except Exception:
        return None


def fallback_answer(question: str, context_chunks: List[RetrievedChunk]) -> str:
    if not context_chunks:
        return "I couldn't find relevant context in your uploaded files."

    leading = context_chunks[0]
    bullet_points = "\n".join(
        f"- [{i+1}] {c.source_name}: {c.text[:220]}..." for i, c in enumerate(context_chunks[:4])
    )
    return (
        f"I could not reach a local LLM endpoint, so here's an extractive summary for: '{question}'.\n\n"
        f"Most relevant evidence appears in [{1}] {leading.source_name}.\n"
        f"Supporting snippets:\n{bullet_points}\n\n"
        "To get generated answers, start Ollama locally and choose an installed model."
    )
