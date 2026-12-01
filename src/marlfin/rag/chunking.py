"""Paragraph-aware chunking with word-window overlap."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    meta: dict = field(default_factory=dict)


def chunk_text(doc_id: str, text: str, max_words: int = 120, overlap: int = 20,
               meta: dict | None = None) -> list[Chunk]:  # fmt: skip
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    chunks: list[Chunk] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            chunks.append(Chunk(f"{doc_id}#{len(chunks)}", doc_id, " ".join(buf), dict(meta or {})))

    for para in (p.strip() for p in text.split("\n\n")):
        words = para.split()
        if not words:
            continue
        if len(buf) + len(words) <= max_words:
            buf.extend(words)
            continue
        flush()
        tail = buf[-overlap:] if overlap else []
        buf = list(tail)
        # paragraph longer than the window: slide over it
        while len(words) > max_words - len(buf):
            take = max_words - len(buf)
            buf.extend(words[:take])
            flush()
            buf = buf[-overlap:] if overlap else []
            words = words[take:]
        buf.extend(words)
    flush()
    return chunks
