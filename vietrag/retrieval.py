"""Sparse, dense and hybrid retrieval over law clauses."""
from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as l2

from .text import TOKENIZERS, expand, normalize


class BM25:
    def __init__(self, texts: list[str], tokenizer: str = "bigram", k1: float = 1.2, b: float = 0.75):
        self.tokenize = TOKENIZERS[tokenizer]
        docs = [Counter(self.tokenize(t)) for t in texts]
        self.vocabulary = {t: i for i, t in enumerate(sorted({t for d in docs for t in d}))}
        tf = np.zeros((len(docs), len(self.vocabulary)), dtype=np.float32)
        for row, doc in enumerate(docs):
            for token, count in doc.items():
                tf[row, self.vocabulary[token]] = count
        df = (tf > 0).sum(axis=0)
        self.idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        self.unseen_idf = float(np.log(1 + (len(docs) + 0.5) / 0.5))
        length = tf.sum(axis=1, keepdims=True)
        self.weights = self.idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / length.mean()))
        self.present = tf > 0

    def scores(self, query: str) -> np.ndarray:
        ids = [self.vocabulary[t] for t in set(self.tokenize(query)) if t in self.vocabulary]
        return self.weights[:, ids].sum(axis=1) if ids else np.zeros(len(self.weights), dtype=np.float32)

    def coverage(self, query: str, row: int) -> float:
        """Share of the query's information (IDF mass) found in one chunk.

        Words the corpus has never seen count fully against coverage, which is the
        useful signal for questions outside the law.
        """
        tokens = set(self.tokenize(query))
        total = found = 0.0
        for token in tokens:
            index = self.vocabulary.get(token)
            weight = self.unseen_idf if index is None else float(self.idf[index])
            total += weight
            if index is not None and self.present[row, index]:
                found += weight
        return found / total if total else 0.0


class LSA:
    """Dense vectors from character n-grams and SVD. Trains in seconds, needs no download."""

    def __init__(self, texts: list[str], dimensions: int = 256, seed: int = 0):
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                          sublinear_tf=True, preprocessor=normalize)
        matrix = self.vectorizer.fit_transform(texts)
        self.svd = TruncatedSVD(min(dimensions, min(matrix.shape) - 1), random_state=seed)
        self.vectors = l2(self.svd.fit_transform(matrix))

    def scores(self, query: str) -> np.ndarray:
        return self.vectors @ l2(self.svd.transform(self.vectorizer.transform([query])))[0]


class E5:
    """Multilingual E5. Optional: downloads about 470 MB from Hugging Face on first use."""

    def __init__(self, texts: list[str], model: str = "intfloat/multilingual-e5-small"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)
        self.vectors = self.model.encode([f"passage: {t}" for t in texts], normalize_embeddings=True)

    def scores(self, query: str) -> np.ndarray:
        return self.vectors @ self.model.encode(f"query: {query}", normalize_embeddings=True)


def rank(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores, kind="stable")


def fuse(rankings: list[np.ndarray], depth: int = 50, constant: int = 60) -> np.ndarray:
    """Reciprocal rank fusion. Uses ranks only, since the raw scores are not comparable."""
    total = np.zeros(len(rankings[0]))
    for ranking in rankings:
        top = ranking[:depth]
        total[top] += 1 / (constant + 1 + np.arange(len(top)))
    return total


class Retriever:
    def __init__(self, chunks: list[dict], sparse: str | None = "bigram", dense: str | None = None,
                 glossary: bool = True):
        if not chunks:
            raise ValueError("No chunks to index")
        if sparse is None and dense is None:
            raise ValueError("Choose at least one of sparse and dense")
        self.chunks, self.glossary = chunks, glossary
        texts = [c["search_text"] for c in chunks]
        self.sparse = BM25(texts, sparse) if sparse else None
        self.dense = {"lsa": LSA, "e5": E5}[dense](texts) if dense else None

    def search(self, question: str, k: int = 5) -> list[dict]:
        if not question.strip() or k < 1:
            return []
        query = expand(question) if self.glossary else question
        parts = [m.scores(query) for m in (self.sparse, self.dense) if m is not None]
        scores = parts[0] if len(parts) == 1 else fuse([rank(p) for p in parts])
        hits = [i for i in rank(scores)[:k] if scores[i] > 0]
        return [{**self.chunks[i], "score": float(scores[i]),
                 "coverage": self.sparse.coverage(query, int(i)) if self.sparse else None} for i in hits]
