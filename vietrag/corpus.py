"""Parse the consolidated Labor Code into chapters, articles and clauses."""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "labor_code"
ARTICLE = re.compile(r"^Điều\s+(\d+)\s*\.\s*(.+)$")
CHAPTER = re.compile(r"^Chương\s+([IVXLC]+)$")
SECTION = re.compile(r"^Mục\s+(\d+)\b\.?\s*(.*)$")
CLAUSE = re.compile(r"^(\d+[a-zđ]?)\.\s+(.+)$")


@dataclass
class Article:
    number: int
    title: str
    chapter: str
    clauses: list[dict] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(c["text"] for c in self.clauses)


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def parse(paragraphs: list[str]) -> list[Article]:
    """Articles must be numbered 1..n without gaps.

    The check matters because the final articles quote other laws, and those quotes
    contain lines that look like headings of this code (for example "Điều 32").
    """
    articles: list[Article] = []
    chapter, chapter_title, awaiting_title = "", "", False
    for raw in paragraphs:
        line = clean(raw)
        if not line:
            continue
        if match := CHAPTER.match(line):
            chapter, chapter_title, awaiting_title = match[1], "", True
            continue
        if SECTION.match(line):
            awaiting_title = False
            continue
        match = ARTICLE.match(line)
        if match and int(match[1]) == len(articles) + 1:
            awaiting_title = False
            articles.append(Article(int(match[1]), match[2], f"Chương {chapter}. {chapter_title}".strip()))
            continue
        if awaiting_title:
            chapter_title = clean(f"{chapter_title} {line}")
            continue
        if not articles or (line.isupper() and not CLAUSE.match(line)):
            continue
        clauses = articles[-1].clauses
        clause = CLAUSE.match(line)
        # Accept only the next clause number (or an inserted one such as "8a").
        last = clauses[-1]["clause"] if clauses else None
        if clause and _follows(last, clause[1]):
            clauses.append({"clause": clause[1], "text": line})
        elif clauses:
            clauses[-1]["text"] += "\n" + line
        else:
            clauses.append({"clause": None, "text": line})
    return articles


def _follows(previous: str | None, current: str) -> bool:
    digits = int(re.match(r"\d+", current)[0])
    if previous is None:
        return digits == 1
    before = int(re.match(r"\d+", previous)[0])
    return digits == before + 1 or (digits == before and current != previous)


def load_articles(path: Path | None = None) -> list[Article]:
    lines = (path or DATA / "articles.jsonl").read_text(encoding="utf-8").splitlines()
    return [Article(**json.loads(line)) for line in lines if line.strip()]


def save_articles(articles: list[Article], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(asdict(a), ensure_ascii=False) + "\n" for a in articles),
        encoding="utf-8", newline="\n")


def chunks(articles: list[Article], level: str = "clause") -> list[dict]:
    """Every chunk repeats its article title, so a clause stays searchable on its own."""
    if level not in ("clause", "article"):
        raise ValueError("level must be 'clause' or 'article'")
    rows = []
    for article in articles:
        head = f"Điều {article.number}. {article.title}"
        parts = article.clauses if level == "clause" else [{"clause": None, "text": article.text}]
        for part in parts:
            suffix = f".{part['clause']}" if part["clause"] else ""
            rows.append({"id": f"{article.number}{suffix}", "article": article.number,
                         "clause": part["clause"], "title": article.title,
                         "chapter": article.chapter, "text": part["text"],
                         "search_text": f"{head}\n{part['text']}"})
    return rows
