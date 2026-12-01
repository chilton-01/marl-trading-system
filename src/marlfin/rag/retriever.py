"""Hybrid retrieval: BM25 (lexical) + dense cosine, fused with reciprocal rank fusion."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from marlfin.rag.chunking import Chunk
from marlfin.rag.embeddings import Embedder, tokenize


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(len(self.tf))
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, c in enumerate(self.tf):
                f = c.get(t, 0)
                if f:
                    norm = self.k1 * (1 - self.b + self.b * self.len[i] / (self.avg or 1.0))
                    s[i] += idf * f * (self.k1 + 1) / (f + norm)
        return s


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]: ...


class HybridRetriever:
    def __init__(self, embedder: Embedder, rrf_k: int = 60, reranker: Reranker | None = None):
        self.embedder, self.rrf_k, self.reranker = embedder, rrf_k, reranker
        self.chunks: list[Chunk] = []
        self._emb = np.zeros((0, embedder.dim), dtype=np.float32)
        self._bm25: BM25 | None = None

    def add(self, chunks: list[Chunk]) -> None:
        self.chunks.extend(chunks)
        self._emb = np.vstack([self._emb, self.embedder.embed([c.text for c in chunks])])
        self._bm25 = BM25([tokenize(c.text) for c in self.chunks])

    def search(self, query: str, k: int = 4, pool: int = 20) -> list[Hit]:
        if not self.chunks or self._bm25 is None:
            return []
        lex = self._bm25.scores(tokenize(query))
        dense = self._emb @ self.embedder.embed([query])[0]
        fused: dict[int, float] = {}
        for scores in (lex, dense):
            for rank, i in enumerate(np.argsort(-scores)[:pool]):
                if scores is lex and scores[i] <= 0:
                    continue  # no lexical match: do not vote
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (self.rrf_k + rank + 1)
        top = sorted(fused.items(), key=lambda kv: -kv[1])[:pool]
        hits = [Hit(self.chunks[i], s) for i, s in top]
        if self.reranker:
            hits = self.reranker.rerank(query, hits)
        return hits[:k]


def evaluate_retrieval(retriever: HybridRetriever, golden: list[tuple[str, set[str]]],
                       k: int = 3) -> dict[str, float]:  # fmt: skip
    """Hit@k and MRR over a golden set of (query, relevant doc ids)."""
    hits_k, rr = [], []
    for q, rel in golden:
        docs = [h.chunk.doc_id for h in retriever.search(q, k=k)]
        hits_k.append(float(any(d in rel for d in docs)))
        rank = next((i + 1 for i, d in enumerate(docs) if d in rel), None)
        rr.append(1.0 / rank if rank else 0.0)
    return {f"hit@{k}": float(np.mean(hits_k)), "mrr": float(np.mean(rr))}
