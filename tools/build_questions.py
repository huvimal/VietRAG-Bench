"""Turn tools/questions.tsv into data/labor_code/questions.jsonl with a fixed dev/test split.

The split depends only on a seeded shuffle, stratified by answerability. It was created once,
before any retrieval experiment, and should not be regenerated after looking at test results.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vietrag.corpus import DATA, clean, load_articles  # noqa: E402

DEV_SHARE = 0.4


def main():
    articles = {a.number: a for a in load_articles()}
    rows, errors = [], []
    for line in (Path(__file__).with_name("questions.tsv")).read_text(encoding="utf-8").splitlines():
        gold, evidence, question = line.split("\t")
        row = {"id": f"q{len(rows) + 1:03d}", "question": question, "answerable": gold != "-"}
        if row["answerable"]:
            number, _, clause = gold.partition(".")
            article = articles[int(number)]
            texts = [c["text"] for c in article.clauses if not clause or c["clause"] == clause]
            if not any(clean(evidence) in clean(t) for t in texts):
                errors.append(f"{row['id']} {gold}: evidence not found: {evidence}")
            row |= {"article": int(number), "clause": clause or None, "evidence": evidence}
        rows.append(row)
    if errors:
        raise SystemExit("\n".join(errors))
    rng = random.Random(20261216)
    for flag in (True, False):
        group = [r for r in rows if r["answerable"] is flag]
        dev = set(rng.sample([r["id"] for r in group], round(len(group) * DEV_SHARE)))
        for row in group:
            row["split"] = "dev" if row["id"] in dev else "test"
    out = DATA / "questions.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print({s: sum(r["split"] == s for r in rows) for s in ("dev", "test")}, "questions written")


if __name__ == "__main__":
    main()
