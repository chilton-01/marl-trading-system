"""Load the markdown knowledge base into a retriever."""

from __future__ import annotations

from pathlib import Path

from marlfin.rag.chunking import chunk_text
from marlfin.rag.embeddings import Embedder, HashingEmbedder
from marlfin.rag.retriever import HybridRetriever

DEFAULT_KB = Path(__file__).resolve().parents[1] / "knowledge"


def build_retriever(kb_dir: str | Path = DEFAULT_KB, embedder: Embedder | None = None) -> HybridRetriever:
    r = HybridRetriever(embedder or HashingEmbedder())
    for p in sorted(Path(kb_dir).glob("*.md")):
        r.add(chunk_text(p.stem, p.read_text(encoding="utf-8"), meta={"source": p.name}))
    return r
