"""Decide whether the law text is likely to cover a question at all.

Two logistic regressions, fitted on dev questions only, with their probabilities averaged:
one over four transparent retrieval features, one over the question's own character n-grams.
Word overlap alone cannot do this job: everyday questions share few words with the law
even when the law answers them, and nearby topics (social insurance, civil service pay)
share many. The text model learns which topics the questions are about.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .corpus import DATA
from .retrieval import Retriever
from .text import GLOSSARY, expand, normalize, syllables

FEATURES = ("glossary_matches", "top_score", "score_gap", "syllable_coverage")
MODEL = DATA / "refusal_model.json"
MODEL_E5 = DATA / "refusal_model_e5.json"
TEXT_WEIGHT = 0.5  # chosen on dev, see reports/refusal.md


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
class TextModel:
    """Logistic regression over TF-IDF of character 2-4-grams of the question."""
    vocabulary: dict[str, int]
    idf: list[float]
    weights: list[float]
    bias: float

    def _vectorizer(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(**TEXT_SETTINGS, vocabulary=self.vocabulary)
        vectorizer.idf_ = np.array(self.idf)
        return vectorizer

    def probability(self, question: str) -> float:
        row = self._vectorizer().transform([question])
        z = float((row @ np.array(self.weights))[0]) + self.bias
        return float(1 / (1 + np.exp(-z)))


TEXT_SETTINGS = {"analyzer": "char_wb", "ngram_range": (2, 4), "sublinear_tf": True, "preprocessor": normalize}


@dataclass
class RefusalModel:
    weights: list[float]
    bias: float
    mean: list[float]
    scale: list[float]
    threshold: float
    text: TextModel | None = None

    def probability(self, values: list[float], question: str | None = None) -> float:
        """Estimated probability that the law covers the question."""
        z = np.dot((np.array(values) - self.mean) / self.scale, self.weights) + self.bias
        p = float(1 / (1 + np.exp(-z)))
        if self.text is not None and question is not None:
            p = (1 - TEXT_WEIGHT) * p + TEXT_WEIGHT * self.text.probability(question)
        return p

    def covers(self, retriever: Retriever, question: str) -> tuple[bool, float]:
        p = self.probability(features(retriever, question), question)
        return p >= self.threshold, p

    @classmethod
    def load(cls, path: Path = MODEL) -> RefusalModel:
        data = json.loads(path.read_text(encoding="utf-8"))
        text = TextModel(**data["text"]) if data.get("text") else None
        return cls(**{k: data[k] for k in ("weights", "bias", "mean", "scale", "threshold")}, text=text)


def fit(x: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> RefusalModel:
    from sklearn.linear_model import LogisticRegression
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    model = LogisticRegression(class_weight="balanced").fit((x - mean) / scale, y)
    return RefusalModel(model.coef_[0].tolist(), float(model.intercept_[0]), mean.tolist(), scale.tolist(), threshold)


def fit_text(questions: list[str], y: np.ndarray) -> TextModel:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vectorizer = TfidfVectorizer(**TEXT_SETTINGS)
    model = LogisticRegression(class_weight="balanced", C=10.0, max_iter=2000).fit(vectorizer.fit_transform(questions), y)
    return TextModel({k: int(v) for k, v in vectorizer.vocabulary_.items()}, vectorizer.idf_.tolist(),
                     model.coef_[0].tolist(), float(model.intercept_[0]))


def fit_both(x: np.ndarray, y: np.ndarray, questions: list[str], threshold: float = 0.5) -> RefusalModel:
    model = fit(x, y, threshold)
    model.text = fit_text(questions, y)
    return model


def out_of_fold(x: np.ndarray, y: np.ndarray, questions: list[str] | None = None, folds: int = 5) -> np.ndarray:
    """Probabilities for each question from a model that never saw it. With questions, includes the text model."""
    from sklearn.model_selection import StratifiedKFold
    p = np.zeros(len(y))
    for train, held in StratifiedKFold(folds, shuffle=True, random_state=0).split(x, y):
        if questions is None:
            model = fit(x[train], y[train])
            p[held] = [model.probability(row) for row in x[held]]
        else:
            model = fit_both(x[train], y[train], [questions[i] for i in train])
            p[held] = [model.probability(x[i], questions[i]) for i in held]
    return p


def outside_dev() -> list[str]:
    return [q for q in (DATA / "refusal_dev.txt").read_text(encoding="utf-8").splitlines() if q.strip()]
