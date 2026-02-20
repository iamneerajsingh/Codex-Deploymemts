from pathlib import Path

from notebooklm_local.ingest import chunk_text, ingest_files
from notebooklm_local.pipeline import NotebookSession


def test_chunk_text_overlap_behavior() -> None:
    text = "A" * 2000
    chunks = chunk_text(text, chunk_size=500, overlap=100)
    assert len(chunks) == 5
    assert len(chunks[0]) == 500


def test_end_to_end_index_and_retrieve(tmp_path: Path) -> None:
    f1 = tmp_path / "notes.txt"
    f1.write_text("Python is popular for data analysis and machine learning.", encoding="utf-8")

    chunks = ingest_files([f1], chunk_size=100, overlap=20)
    assert chunks

    session = NotebookSession()
    session.index_files([f1], chunk_size=100, overlap=20)
    answer, retrieved = session.ask("What is Python popular for?", top_k=3)

    assert retrieved
    assert "Python" in retrieved[0].text
    assert isinstance(answer, str)
