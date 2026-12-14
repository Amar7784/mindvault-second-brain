"""Hybrid retrieval: BM25 keyword search + vector search, fused with Reciprocal Rank Fusion,
then reranked. Also computes the relevance score that decides whether to refuse."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .chunking import Chunk
from .text import synonyms, tokenize


@dataclass
class Hit:
    chunk: Chunk
    relevance: float = 0.0  # 0..1, what the refusal threshold is compared against
    fused: float = 0.0  # reciprocal rank fusion score
    keyword_rank: int | None = None
    vector_rank: int | None = None
    bm25: float = 0.0
    cosine: float = 0.0


class BM25:
    """Okapi BM25 over pre-tokenised chunks. Small and dependency-free."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [list(d) for d in docs]
        self.n = len(docs)
        self.lengths = np.array([len(d) for d in docs], dtype="float32")
        self.avgdl = float(self.lengths.mean()) if self.n else 0.0
        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for d in docs:
            counts: dict[str, int] = {}
            for t in d:
                counts[t] = counts.get(t, 0) + 1
            self.tf.append(counts)
            for t in counts:
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        # A word the vault has never seen is treated as the rarest possible word.
        self.unknown_idf = math.log(1 + (self.n + 0.5) / 0.5) if self.n else 1.0

    def idf_of(self, term: str) -> float:
        return self.idf.get(term, self.unknown_idf)

    def known(self, term: str) -> bool:
        return term in self.idf

    def scores(self, query_terms: list[str]) -> np.ndarray:
        out = np.zeros(self.n, dtype="float32")
        if not self.n:
            return out
        for t in set(query_terms):
            if t not in self.idf:
                continue
            idf = self.idf[t]
            for i, counts in enumerate(self.tf):
                f = counts.get(t)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avgdl or 1))
                    out[i] += idf * f * (self.k1 + 1) / norm
        return out


def coverage(query_terms: list[str], chunk_terms: set[str], idf, known=lambda t: True) -> float:
    """IDF-weighted share of the question's terms that appear in the passage (0..1).
    A term counts as found if it or one of its synonyms is there. Missing rare words
    (names, codes, topics the vault never mentions) pull the score down hardest."""
    total = found = 0.0
    for t in set(query_terms):
        group = {t} | synonyms(t)
        known_group = [x for x in group if known(x)]
        weight = idf(t) if known(t) or not known_group else min(idf(x) for x in known_group)
        total += weight
        if group & chunk_terms:
            found += weight
    return found / total if total else 0.0


def rrf(rankings: list[list[int]], k: int) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused


# --------------------------------------------------------------------------- rerankers
class Reranker(Protocol):
    name: str

    def score(self, query: str, query_terms: list[str], hits: list[Hit], bm25: "BM25") -> list[float]: ...


class LexicalReranker:
    """Offline reranker: blends term coverage with vector similarity. Also used for 'none'."""

    name = "lexical"

    def score(self, query: str, query_terms: list[str], hits: list[Hit], bm25: BM25) -> list[float]:
        return [0.75 * coverage(query_terms, set(tokenize(h.chunk.text)), bm25.idf_of, bm25.known)
                + 0.25 * max(h.cosine, 0.0) for h in hits]


class CrossEncoderReranker:
    """A cross-encoder reads question and passage together: the strongest reranker, run locally via fastembed."""

    name = "cross-encoder"

    def __init__(self, model_name: str) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(model_name=model_name)

    def score(self, query: str, query_terms: list[str], hits: list[Hit], bm25: BM25) -> list[float]:
        raw = list(self.model.rerank(query, [h.chunk.text for h in hits]))
        return [1 / (1 + math.exp(-float(s))) for s in raw]


def build_reranker(settings) -> Reranker:
    if settings.reranker == "cross-encoder":
        return CrossEncoderReranker(settings.cross_encoder_model)
    return LexicalReranker()


# --------------------------------------------------------------------------- the search itself
def hybrid_search(
    query: str,
    chunks: list[Chunk],
    bm25: BM25,
    vectors: np.ndarray | None,
    query_vector: np.ndarray | None,
    *,
    mode: str = "hybrid",
    reranker: Reranker | None = None,
    use_reranker: bool = True,
    candidates: int = 12,
    rrf_k: int = 60,
) -> list[Hit]:
    """Return hits ordered best first. `relevance` is always filled in, so callers can refuse."""
    terms = tokenize(query)
    if not chunks:
        return []
    keyword_ranking: list[int] = []
    vector_ranking: list[int] = []
    kw = bm25.scores(terms + sorted({s for t in terms for s in synonyms(t)}))
    if mode in ("hybrid", "keyword"):
        keyword_ranking = [int(i) for i in np.argsort(-kw) if kw[i] > 0]
    cos = np.zeros(len(chunks), dtype="float32")
    if vectors is not None and query_vector is not None and vectors.shape[1] == query_vector.shape[-1]:
        cos = vectors @ query_vector.reshape(-1)
    if mode in ("hybrid", "vector"):
        vector_ranking = [int(i) for i in np.argsort(-cos) if cos[i] > 0]

    fused = rrf([r for r in (keyword_ranking, vector_ranking) if r], rrf_k)
    order = sorted(fused, key=lambda i: -fused[i])[:candidates]
    kw_pos = {idx: r for r, idx in enumerate(keyword_ranking, start=1)}
    vec_pos = {idx: r for r, idx in enumerate(vector_ranking, start=1)}
    hits = [Hit(chunk=chunks[i], fused=fused[i], keyword_rank=kw_pos.get(i), vector_rank=vec_pos.get(i),
                bm25=float(kw[i]), cosine=float(cos[i])) for i in order]
    if not hits:
        return []

    scorer = reranker if (reranker is not None and use_reranker) else LexicalReranker()
    for h, s in zip(hits, scorer.score(query, terms, hits, bm25)):
        h.relevance = float(s)
    if use_reranker:
        hits.sort(key=lambda h: (-h.relevance, -h.fused))
    return hits
