"""
BM25 sparse vectors for keyword search, with no model download.

Documents get BM25 term-frequency weights; Qdrant applies IDF on the server
(the collection's sparse vector uses `Modifier.IDF`). Queries get weight 1 per term,
so the final score is standard BM25. Token ids are stable CRC32 hashes.
"""

import re
import zlib
from collections import Counter

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

# Small English stopword list. Kept short on purpose: names, numbers and
# domain words are exactly what keyword search is for.
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "he",
        "her",
        "his",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    }
)

K1 = 1.2
B = 0.75
AVG_DOC_LEN = 20.0  # typical transcript segment / caption length in tokens


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def _token_id(token: str) -> int:
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


def _to_sparse(weights: dict[int, float]) -> tuple[list[int], list[float]]:
    indices = sorted(weights)
    return indices, [weights[i] for i in indices]


def encode_document(text: str) -> tuple[list[int], list[float]]:
    """BM25 term-frequency part for a document."""
    tokens = tokenize(text)
    if not tokens:
        return [], []
    doc_len = len(tokens)
    norm = K1 * (1 - B + B * doc_len / AVG_DOC_LEN)
    weights: dict[int, float] = {}
    for token, tf in Counter(tokens).items():
        idx = _token_id(token)
        weights[idx] = weights.get(idx, 0.0) + tf * (K1 + 1) / (tf + norm)
    return _to_sparse(weights)


def encode_query(text: str) -> tuple[list[int], list[float]]:
    """Each unique query term weighs 1; IDF is applied by Qdrant."""
    return _to_sparse({_token_id(t): 1.0 for t in set(tokenize(text))})
