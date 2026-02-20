from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from .ingest import SourceChunk, ingest_files
from .llm import ask_ollama, build_prompt, fallback_answer
from .vector_store import LocalVectorStore, RetrievedChunk


@dataclass
class NotebookSession:
    chunks: List[SourceChunk] = field(default_factory=list)
    vector_store: LocalVectorStore = field(default_factory=LocalVectorStore)

    def index_files(self, files: List[Path], chunk_size: int = 900, overlap: int = 150) -> int:
        self.chunks = ingest_files(files, chunk_size=chunk_size, overlap=overlap)
        self.vector_store.fit(self.chunks)
        return len(self.chunks)

    def ask(self, question: str, model: str = "llama3.1:8b", top_k: int = 5) -> tuple[str, List[RetrievedChunk]]:
        retrieved = self.vector_store.search(question, top_k=top_k)
        prompt = build_prompt(question, retrieved)
        answer = ask_ollama(prompt, model=model)
        if not answer:
            answer = fallback_answer(question, retrieved)
        return answer, retrieved
