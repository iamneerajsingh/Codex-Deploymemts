from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

@dataclass
class SourceChunk:
    source_name: str
    chunk_id: int
    text: str


def load_text_from_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if suffix == ".docx":
        from docx import Document

        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    normalized = " ".join(text.split())
    if not normalized:
        return []

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: List[str] = []
    start = 0
    step = chunk_size - overlap

    while start < len(normalized):
        end = min(len(normalized), start + chunk_size)
        chunk = normalized[start:end]
        if chunk:
            chunks.append(chunk)
        start += step

    return chunks


def ingest_files(paths: Iterable[Path], chunk_size: int = 900, overlap: int = 150) -> List[SourceChunk]:
    all_chunks: List[SourceChunk] = []

    for path in paths:
        text = load_text_from_file(path)
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for idx, chunk in enumerate(chunks):
            all_chunks.append(SourceChunk(source_name=path.name, chunk_id=idx, text=chunk))

    return all_chunks
