import re
import zlib
from collections import Counter
from collections.abc import Callable, Sequence

import snowballstemmer
from qdrant_client.models import SparseVector

# Preserves words, percentages (50%), hyphenated models (Spinmatron-2737), filenames (Dungeonchest.xml)
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*%?")

DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "and",
        "or",
        "but",
        "not",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "as",
        "by",
        "from",
        "can",
        "will",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "you",
        "your",
        "we",
        "they",
        "their",
    }
)


class BM25Encoder:
    """Stateless BM25 sparse vector encoder using Hashing Trick for Qdrant Modifier.IDF."""

    def __init__(
        self,
        *,
        k1: float = 1.2,
        b: float = 0.75,
        avgdl: float = 155.0,
        stopwords: frozenset[str] | set[str] | None = None,
        use_stemming: bool = True,
        language: str = "english",
        stemmer: Callable[[str], str] | None = None,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.avgdl = avgdl
        self.stopwords = DEFAULT_STOPWORDS if stopwords is None else stopwords
        if stemmer is not None:
            self.stemmer: Callable[[str], str] | None = stemmer
        elif use_stemming:
            self.stemmer = snowballstemmer.stemmer(language).stemWord
        else:
            self.stemmer = None

    @staticmethod
    def hash_token(token: str) -> int:
        """Deterministically hash a token into a positive 31-bit integer index."""
        return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF

    def tokenize(self, text: str) -> list[str]:
        """Extract normalized tokens while preserving GTNH technical identifiers."""
        raw_tokens = TOKEN_PATTERN.findall(text.lower())
        tokens: list[str] = []
        for token in raw_tokens:
            if len(token) < 2 or token in self.stopwords:
                continue
            if self.stemmer is not None and len(token) >= 3 and token.isalpha():
                token = self.stemmer(token)
            tokens.append(token)
        return tokens

    def encode_document(self, text: str) -> SparseVector:
        """Encode a document chunk into a BM25 TF sparse vector (IDF handled by Qdrant)."""
        tokens = self.tokenize(text)
        if not tokens:
            return SparseVector(indices=[], values=[])

        doc_len = len(tokens)
        counts = Counter(tokens)
        weights: dict[int, float] = {}

        for token, tf in counts.items():
            denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl))
            score = (tf * (self.k1 + 1.0)) / denom
            idx = self.hash_token(token)
            weights[idx] = weights.get(idx, 0.0) + score

        sorted_items = sorted(weights.items())
        return SparseVector(
            indices=[idx for idx, _ in sorted_items],
            values=[val for _, val in sorted_items],
        )

    def encode_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        """Encode a sequence of document texts into BM25 sparse vectors."""
        return [self.encode_document(text) for text in texts]

    def encode_query(self, query: str) -> SparseVector:
        """Encode a search query into a sparse vector with unit weights for Qdrant IDF."""
        tokens = self.tokenize(query)
        if not tokens:
            return SparseVector(indices=[], values=[])

        indices = sorted({self.hash_token(token) for token in tokens})
        return SparseVector(indices=indices, values=[1.0] * len(indices))
