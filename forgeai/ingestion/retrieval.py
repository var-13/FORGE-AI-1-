"""Hybrid local BM25 + TF-IDF cosine retriever (zero external vector DB required)."""

from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from forgeai.core.schemas import DocumentChunk, RetrievalConfig

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_.\-]+")


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


class HybridRetriever:
    """Reproducible local hybrid retriever combining BM25 and TF-IDF cosine similarity."""

    def __init__(self, chunks: list[DocumentChunk], config: RetrievalConfig | None = None) -> None:
        self.chunks = chunks
        self.config = config or RetrievalConfig()
        self._corpus_tokens = [_tokenize(c.text + " " + c.source_file) for c in chunks]
        self._bm25 = BM25Okapi(self._corpus_tokens) if chunks else None

        if chunks:
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            self._tfidf_matrix = self._vectorizer.fit_transform([c.text for c in chunks])
        else:
            self._vectorizer = None
            self._tfidf_matrix = None

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        allowed_sources: list[str] | None = None,
    ) -> list[DocumentChunk]:
        """Return top-k relevant DocumentChunks ranked by hybrid score."""
        if not self.chunks or not query.strip():
            return []

        k = top_k or self.config.top_k
        lexical_weight = self.config.lexical_weight
        semantic_weight = 1.0 - lexical_weight

        q_tokens = _tokenize(query)
        bm25_scores = (
            np.array(self._bm25.get_scores(q_tokens), dtype=float)
            if self._bm25 is not None and q_tokens
            else np.zeros(len(self.chunks), dtype=float)
        )
        if bm25_scores.max() > 0:
            bm25_scores = bm25_scores / bm25_scores.max()

        if self._vectorizer is not None and self._tfidf_matrix is not None:
            q_vec = self._vectorizer.transform([query])
            tfidf_scores = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
            if tfidf_scores.max() > 0:
                tfidf_scores = tfidf_scores / tfidf_scores.max()
        else:
            tfidf_scores = np.zeros(len(self.chunks), dtype=float)

        combined = (lexical_weight * bm25_scores) + (semantic_weight * tfidf_scores)

        allowed_set = set(allowed_sources) if allowed_sources else None
        ranked_indices = np.argsort(-combined)
        results: list[DocumentChunk] = []
        for idx in ranked_indices:
            chunk = self.chunks[int(idx)]
            if allowed_set is not None and chunk.source_file not in allowed_set:
                continue
            if combined[int(idx)] <= 0 and results:
                continue
            results.append(chunk)
            if len(results) >= k:
                break
        return results
