"""Check a generated answer against the clauses it was given.

Citations look like [Điều 25.2] (article.clause) or [Điều 110]. The check is mechanical:
it catches invented citations, uncited claims and numbers that are not in the cited clause.
It does not prove that the clause supports the meaning of the sentence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import normalize

CITATION = re.compile(r"\[Điều\s+(\d+(?:\.\d+[a-zđ]?)?)\]", re.IGNORECASE)
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
REFUSAL = "Không tìm thấy quy định phù hợp"


@dataclass
class Check:
    valid: bool
    problems: list[str] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)


def numbers(text: str) -> set[str]:
    return {n.lstrip("0") or "0" for n in NUMBER.findall(text)}


def sentences(text: str) -> list[str]:
    """Split on line breaks and sentence ends; a citation stays with the sentence before it."""
    parts = re.split(r"\n+|(?<=[.!?])\s+(?!\[)", text.strip())
    return [p.strip(" -•*\t") for p in parts if re.search(r"\w", CITATION.sub("", p))]


def check(answer: str, hits: list[dict]) -> Check:
    if normalize(answer).startswith(normalize(REFUSAL)):
        return Check(True)
    sources = {h["id"]: h["text"] for h in hits}
    problems, cited = [], []
    for sentence in sentences(answer):
        ids = CITATION.findall(sentence)
        if not ids:
            problems.append(f"Thiếu trích dẫn: {sentence[:80]}")
            continue
        unknown = [i for i in ids if i not in sources]
        problems += [f"Điều {i} không có trong nguồn đã cung cấp" for i in unknown]
        known = [i for i in ids if i in sources]
        cited += known
        if known and not unknown:
            missing = numbers(CITATION.sub("", sentence)) - numbers(" ".join(sources[i] for i in known))
            if missing:
                problems.append(f"Số {', '.join(sorted(missing))} không có trong điều khoản được trích dẫn")
    if not cited and not problems:
        problems.append("Câu trả lời rỗng")
    return Check(not problems, problems, list(dict.fromkeys(cited)))
