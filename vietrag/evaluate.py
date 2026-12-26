"""Compare retrieval configurations and calibrate when to refuse.

    python -m vietrag.evaluate                  # compare on dev, report the chosen one on test
    python -m vietrag.evaluate --check          # fail if the committed quality floor is broken
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .corpus import DATA, chunks, clean, load_articles
from .refusal import (
    FEATURES,
    MODEL,
    MODEL_E5,
    RefusalModel,
    features,
    fit_both,
    out_of_fold,
    outside_dev,
)
from .retrieval import Retriever

REPORTS = Path(__file__).resolve().parent.parent / "reports"
CONFIGS = {
    "BM25 syllable": dict(sparse="syllable", glossary=False),
    "BM25 word (underthesea)": dict(sparse="word", glossary=False),
    "BM25 bigram": dict(sparse="bigram", glossary=False),
    "LSA": dict(sparse=None, dense="lsa", glossary=False),
    "Hybrid bigram + LSA": dict(sparse="bigram", dense="lsa", glossary=False),
    "BM25 bigram + glossary": dict(sparse="bigram", glossary=True),
    "BM25 word + glossary": dict(sparse="word", glossary=True),
    "Hybrid bigram + LSA + glossary": dict(sparse="bigram", dense="lsa", glossary=True),
}


def load_questions() -> list[dict]:
    return [json.loads(line) for line in (DATA / "questions.jsonl").read_text(encoding="utf-8").splitlines()]


def unique_articles(hits: list[dict]) -> list[int]:
    return list(dict.fromkeys(h["article"] for h in hits))


def score_question(question: dict, hits: list[dict]) -> dict:
    """Article metrics check the right law; evidence metrics check the sentence that answers."""
    articles = unique_articles(hits)
    position = articles.index(question["article"]) + 1 if question["article"] in articles else None
    evidence = clean(question["evidence"])
    found = next((i for i, h in enumerate(hits, 1) if h["article"] == question["article"]
                  and evidence in clean(h["text"])), None)
    return {"id": question["id"], "article_rank": position, "evidence_rank": found}


def summarize(rows: list[dict]) -> dict:
    def at(key, k):
        return sum(r[key] is not None and r[key] <= k for r in rows) / len(rows)
    return {"n": len(rows), "article@1": at("article_rank", 1), "article@3": at("article_rank", 3),
            "article@5": at("article_rank", 5),
            "mrr@10": sum(1 / r["article_rank"] for r in rows if r["article_rank"] and r["article_rank"] <= 10) / len(rows),
            "evidence@1": at("evidence_rank", 1), "evidence@5": at("evidence_rank", 5)}


def bootstrap(values: np.ndarray, rounds: int = 10_000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (rounds, len(values)))].mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def hit(rows: list[dict], key: str, k: int) -> np.ndarray:
    return np.array([float(r[key] is not None and r[key] <= k) for r in rows])


def run(retriever: Retriever, questions: list[dict]) -> tuple[list[dict], float]:
    rows, started = [], time.perf_counter()
    for question in questions:
        rows.append(score_question(question, retriever.search(question["question"], k=20)))
    return rows, 1000 * (time.perf_counter() - started) / len(questions)


def refusal_counts(model: RefusalModel, retriever: Retriever, questions: list[dict]) -> dict:
    covered = {q["id"]: model.covers(retriever, q["question"])[0] for q in questions}
    inside = [q["id"] for q in questions if q["answerable"]]
    outside = [q["id"] for q in questions if not q["answerable"]]
    return {"inside": len(inside), "inside_refused": sum(not covered[i] for i in inside),
            "outside": len(outside), "outside_refused": sum(not covered[i] for i in outside)}


def train_refusal(retriever: Retriever, dev: list[dict], keep: float = 0.9) -> tuple[RefusalModel, dict]:
    """Fit on dev. The threshold is the strictest one that keeps `keep` of answerable questions out of fold."""
    from sklearn.metrics import roc_auc_score
    extra = outside_dev()
    texts = [q["question"] for q in dev] + extra
    x = np.array([features(retriever, q) for q in texts])
    y = np.array([int(q["answerable"]) for q in dev] + [0] * len(extra))
    p = out_of_fold(x, y, texts)
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    threshold = float(max(t for t in grid if (p[y == 1] >= t).mean() >= keep))
    return fit_both(x, y, texts, threshold), {
        "questions": len(y), "out_of_fold_auc": float(roc_auc_score(y, p)), "threshold": threshold,
        "out_of_fold_inside_kept": float((p[y == 1] >= threshold).mean()),
        "out_of_fold_outside_refused": float((p[y == 0] < threshold).mean())}


def build(config: dict, level: str = "clause") -> Retriever:
    return Retriever(chunks(load_articles(), level), **config)


def full_report(include_e5: bool = False) -> dict:
    questions = load_questions()
    answerable = {s: [q for q in questions if q["answerable"] and q["split"] == s] for s in ("dev", "test")}
    configs = dict(CONFIGS)
    if include_e5:
        configs |= {"E5-small": dict(sparse=None, dense="e5", glossary=False),
                    "Hybrid bigram + E5 + glossary": dict(sparse="bigram", dense="e5", glossary=True)}
    results, kept = {}, {}
    for name, config in configs.items():
        retriever = build(config)
        retriever.search("khởi động", k=1)
        dev, _ = run(retriever, answerable["dev"])
        test, latency = run(retriever, answerable["test"])
        results[name] = {"dev": summarize(dev), "test": summarize(test), "latency_ms": round(latency, 2)}
        kept[name] = (retriever, test)
    # The refusal features read BM25 scores, so the chosen setup must have a sparse part.
    chosen = max((n for n, c in configs.items() if c.get("sparse")),
                 key=lambda n: (results[n]["dev"]["mrr@10"], results[n]["dev"]["evidence@5"]))
    retriever, rows = kept[chosen]
    baseline = kept["BM25 syllable"][1]
    model, training = train_refusal(retriever, [q for q in questions if q["split"] == "dev"])
    intervals = {m: bootstrap(hit(rows, key, k)) for m, key, k in
                 (("article@1", "article_rank", 1), ("article@5", "article_rank", 5), ("evidence@5", "evidence_rank", 5))}
    lookup = {q["id"]: q for q in questions}
    return {
        "corpus_sha256": json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))["corpus_sha256"],
        "questions_sha256": hashlib.sha256((DATA / "questions.jsonl").read_bytes()).hexdigest(),
        "python": platform.python_version(), "chosen_on_dev": chosen, "results": results,
        "chosen_test_intervals_95": intervals,
        "gain_over_baseline_article@5": {
            "mean": float((hit(rows, "article_rank", 5) - hit(baseline, "article_rank", 5)).mean()),
            "interval_95": bootstrap(hit(rows, "article_rank", 5) - hit(baseline, "article_rank", 5))},
        "refusal": {"training": training, "model": {"features": FEATURES, **asdict(model)},
                    "test": refusal_counts(model, retriever, [q for q in questions if q["split"] == "test"])},
        "test_misses": [{"id": r["id"], "question": lookup[r["id"]]["question"], "expected_article": lookup[r["id"]]["article"],
                         "returned_articles": unique_articles(retriever.search(lookup[r["id"]]["question"], 20))[:5]}
                        for r in rows if r["article_rank"] is None or r["article_rank"] > 5],
    }


def markdown(report: dict) -> str:
    head = ("| Configuration | Article@1 | Article@3 | Article@5 | MRR@10 | Evidence@1 | Evidence@5 | ms/query |\n"
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
    keys = ("article@1", "article@3", "article@5", "mrr@10", "evidence@1", "evidence@5")
    lines = ["# Retrieval results\n", f"Chosen on dev: **{report['chosen_on_dev']}**\n"]
    for split in ("test", "dev"):
        rows = "".join(f"| {name} | " + " | ".join(f"{r[split][k]:.3f}" for k in keys) + f" | {r['latency_ms']:.1f} |\n"
                       for name, r in report["results"].items())
        n = next(iter(report["results"].values()))[split]["n"]
        lines.append(f"## {split.capitalize()} ({n} answerable questions)\n\n{head}{rows}")
    lines.append("## 95% bootstrap intervals for the chosen configuration (test)\n\n" + "".join(
        f"- {k}: {v[0]:.3f} to {v[1]:.3f}\n" for k, v in report["chosen_test_intervals_95"].items()))
    r, t = report["refusal"]["test"], report["refusal"]["training"]
    lines.append(f"## Refusal\n\nFitted on {t['questions']} dev questions, out-of-fold AUC {t['out_of_fold_auc']:.3f}, "
                 f"threshold {t['threshold']:.2f}.\n\n- Test questions outside the law, refused: {r['outside_refused']}/{r['outside']}\n"
                 f"- Test questions inside the law, wrongly refused: {r['inside_refused']}/{r['inside']}\n")
    lines.append("## Test questions missed at 5\n\n" + "".join(
        f"- {m['id']}: {m['question']} Expected Điều {m['expected_article']}, got {m['returned_articles']}\n"
        for m in report["test_misses"]))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare the chosen setup with reports/floor.json")
    parser.add_argument("--e5", action="store_true", help="also measure multilingual E5 (downloads a model)")
    args = parser.parse_args()
    report = full_report(args.e5)
    if args.check:
        floor = json.loads((REPORTS / "floor.json").read_text(encoding="utf-8"))
        actual = report["results"][floor["configuration"]]["dev"]
        broken = {k: (round(actual[k], 3), v) for k, v in floor["dev_minimum"].items() if actual[k] < v}
        print("Quality floor broken:" if broken else "Quality floor holds:", broken or floor["dev_minimum"])
        return int(bool(broken))
    REPORTS.mkdir(exist_ok=True)
    name = "retrieval-e5" if args.e5 else "retrieval"
    (MODEL_E5 if args.e5 else MODEL).write_text(json.dumps(report["refusal"]["model"], ensure_ascii=False) + "\n",
                                                encoding="utf-8", newline="\n")
    # The text model's vocabulary lives in the model file; the report only says how large it is.
    text = report["refusal"]["model"].get("text")
    if text:
        report["refusal"]["model"]["text"] = {"vocabulary_size": len(text["vocabulary"])}
    (REPORTS / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (REPORTS / f"{name}.md").write_text(markdown(report), encoding="utf-8", newline="\n")
    print(markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
