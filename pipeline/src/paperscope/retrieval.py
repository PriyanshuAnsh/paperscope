"""Search methods compared in the ablation: BM25, dense embeddings, their RRF fusion,
and cross-encoder reranking."""

import bm25s
import numpy as np

from paperscope.arxiv import Paper
from paperscope.text import paper_text, query_text


class BM25Index:
    def __init__(self, papers: list[Paper]):
        self.ids = [p.id for p in papers]
        self.retriever = bm25s.BM25()
        self.retriever.index(bm25s.tokenize([paper_text(p) for p in papers], stopwords="en"))

    def search(self, query: str, k: int = 10) -> list[str]:
        tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        if not tokens.vocab:
            return []
        docs, _ = self.retriever.retrieve(tokens, k=min(k, len(self.ids)), show_progress=False)
        return [self.ids[i] for i in docs[0]]


class DenseIndex:
    """Exact cosine search over normalised embeddings (50k x 384 fits in memory)."""

    def __init__(self, model, papers: list[Paper], vectors: np.ndarray | None = None):
        self.model = model
        self.ids = [p.id for p in papers]
        if vectors is None:
            vectors = model.encode(
                [paper_text(p) for p in papers],
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=len(papers) > 1000,
            )
        self.vectors = np.asarray(vectors, dtype=np.float32)

    def search(self, query: str, k: int = 10) -> list[str]:
        q = self.model.encode([query_text(query)], normalize_embeddings=True)[0]
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]
        return [self.ids[i] for i in top]


def rrf(lists: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank of d)."""
    scores: dict[str, float] = {}
    for ranked in lists:
        for rank, doc in enumerate(ranked, 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda d: (-scores[d], d))


def rerank(
    cross_encoder, query: str, candidates: list[str], papers: dict[str, Paper], top: int = 10
):
    if not candidates:
        return []
    scores = cross_encoder.predict([(query, paper_text(papers[c])) for c in candidates])
    order = np.argsort(-np.asarray(scores))
    return [candidates[i] for i in order[:top]]
