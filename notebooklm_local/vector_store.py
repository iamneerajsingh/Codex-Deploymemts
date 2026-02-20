from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List

from .ingest import SourceChunk

TOKEN_RE = re.compile(r"[a-zA-Z0-9']+")


@dataclass
class RetrievedChunk:
    source_name: str
    chunk_id: int
    text: str
    score: float


class LocalVectorStore:
    def __init__(self) -> None:
        self._chunks: List[SourceChunk] = []
        self._vectors: List[Counter[str]] = []
        self._idf: dict[str, float] = {}

    def _tokenize(self, text: str) -> List[str]:
        return [t.lower() for t in TOKEN_RE.findall(text)]

    def fit(self, chunks: Iterable[SourceChunk]) -> None:
        self._chunks = list(chunks)
        self._vectors = []
        self._idf = {}
        if not self._chunks:
            return

        doc_freq: Counter[str] = Counter()
        tokenized_docs: List[List[str]] = []
        for chunk in self._chunks:
            tokens = self._tokenize(chunk.text)
            tokenized_docs.append(tokens)
            doc_freq.update(set(tokens))

        total_docs = len(self._chunks)
        self._idf = {term: math.log((1 + total_docs) / (1 + df)) + 1.0 for term, df in doc_freq.items()}

        for tokens in tokenized_docs:
            tf = Counter(tokens)
            vec = Counter({term: freq * self._idf.get(term, 0.0) for term, freq in tf.items()})
            self._vectors.append(vec)

    def _cosine(self, a: Counter[str], b: Counter[str]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(v * b.get(k, 0.0) for k, v in a.items())
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        if not self._chunks:
            return []

        q_tf = Counter(self._tokenize(query))
        q_vec = Counter({term: freq * self._idf.get(term, 0.0) for term, freq in q_tf.items()})

        scored = []
        for idx, vec in enumerate(self._vectors):
            score = self._cosine(q_vec, vec)
            if score > 0:
                scored.append((score, idx))

        scored.sort(reverse=True)
        results: List[RetrievedChunk] = []
        for score, idx in scored[:top_k]:
            chunk = self._chunks[idx]
            results.append(
                RetrievedChunk(
                    source_name=chunk.source_name,
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    score=float(score),
                )
            )
        return results
