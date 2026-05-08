from __future__ import annotations

from dataclasses import dataclass
import math
import re
from collections import Counter, defaultdict

from src.models import DocumentChunk


@dataclass(frozen=True)
class RetrievalResult:
    chunk: DocumentChunk
    score: float


class HybridRetriever:
    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self.documents = [_token_counts(chunk.text) for chunk in chunks]
        self.document_frequency = _document_frequency(self.documents)
        self.document_count = len(chunks)

    def search(self, query: str, top_k: int = 6) -> list[RetrievalResult]:
        query_vector = self._tfidf(_token_counts(query))
        scored = []
        for index, document in enumerate(self.documents):
            score = _cosine(query_vector, self._tfidf(document))
            if score > 0:
                scored.append(RetrievalResult(chunk=self.chunks[index], score=score))
        return sorted(scored, key=lambda result: result.score, reverse=True)[:top_k]

    def _tfidf(self, counts: Counter[str]) -> dict[str, float]:
        vector = {}
        for token, count in counts.items():
            df = self.document_frequency.get(token, 0)
            idf = math.log((1 + self.document_count) / (1 + df)) + 1
            vector[token] = (1 + math.log(count)) * idf
        return vector


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "of", "on", "or", "that", "the", "their",
    "this", "to", "was", "were", "with",
}


def _tokens(text: str) -> list[str]:
    raw = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", text.lower())
    words = [token for token in raw if token not in STOP_WORDS]
    bigrams = [f"{left} {right}" for left, right in zip(words, words[1:])]
    return words + bigrams


def _token_counts(text: str) -> Counter[str]:
    return Counter(_tokens(text))


def _document_frequency(documents: list[Counter[str]]) -> dict[str, int]:
    frequency: defaultdict[str, int] = defaultdict(int)
    for document in documents:
        for token in document:
            frequency[token] += 1
    return dict(frequency)


def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    numerator = sum(value * right.get(token, 0.0) for token, value in left.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)
