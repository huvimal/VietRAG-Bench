"""Decide whether the law text is likely to cover a question at all.

A logistic regression over four transparent features, fitted on dev questions only.
Word overlap alone cannot do this job: everyday questions share few words with the law
even when the law answers them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .corpus import DATA
from .retrieval import Retriever
from .text import GLOSSARY, expand, syllables

FEATURES = ("glossary_matches", "top_score", "score_gap", "syllable_coverage")
MODEL = DATA / "refusal_model.json"
MODEL_E5 = DATA / "refusal_model_e5.json"


def features(retriever: Retriever, question: str) -> list[float]:
    """top_score is BM25 of the best clause per query token, so long questions do not win by length."""
    hits = retriever.search(question, k=5)
    units = set(syllables(question))
    if not hits or not units or retriever.sparse is None:
        return [0.0] * len(FEATURES)
    matches = sum(legal in expand(question)[len(question):] for legal in set(GLOSSARY.values()))
    size = len(set(retriever.sparse.tokenize(expand(question))))
    scores = [h["score"] for h in hits]
    found = set(syllables(" ".join(h["search_text"] for h in hits[:3])))
    return [float(min(matches, 4)), scores[0] / size, (scores[0] - scores[-1]) / scores[0], len(units & found) / len(units)]


@dataclass
class RefusalModel:
    weights: list[float]
    bias: float
    mean: list[float]
    scale: list[float]
    threshold: float

    def probability(self, values: list[float]) -> float:
        """Estimated probability that the law covers the question."""
        z = np.dot((np.array(values) - self.mean) / self.scale, self.weights) + self.bias
        return float(1 / (1 + np.exp(-z)))

    def covers(self, retriever: Retriever, question: str) -> tuple[bool, float]:
        p = self.probability(features(retriever, question))
        return p >= self.threshold, p

    @classmethod
    def load(cls, path: Path = MODEL) -> RefusalModel:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**{k: data[k] for k in ("weights", "bias", "mean", "scale", "threshold")})


def fit(x: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> RefusalModel:
    from sklearn.linear_model import LogisticRegression
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    model = LogisticRegression(class_weight="balanced").fit((x - mean) / scale, y)
    return RefusalModel(model.coef_[0].tolist(), float(model.intercept_[0]), mean.tolist(), scale.tolist(), threshold)


def out_of_fold(x: np.ndarray, y: np.ndarray, folds: int = 5) -> np.ndarray:
    from sklearn.model_selection import StratifiedKFold
    p = np.zeros(len(y))
    for train, held in StratifiedKFold(folds, shuffle=True, random_state=0).split(x, y):
        model = fit(x[train], y[train])
        p[held] = [model.probability(row) for row in x[held]]
    return p


def outside_dev() -> list[str]:
    return [q for q in (DATA / "refusal_dev.txt").read_text(encoding="utf-8").splitlines() if q.strip()]
