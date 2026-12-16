"""Build data/labor_code from the official DOCX published in Công báo.

    python tools/build_corpus.py path/to/2026_131_18_VBHN-VPQH.docx
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vietrag.corpus import DATA, chunks, parse, save_articles  # noqa: E402


def visible_text(paragraph):
    """Drop superscript footnote markers: "1.[4] Lao động nữ" would otherwise read "1.4"."""
    return "".join(run.text for run in paragraph.runs if not run.font.superscript)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docx", type=Path)
    args = parser.parse_args()
    from docx import Document
    articles = parse([visible_text(p) for p in Document(str(args.docx)).paragraphs])
    if len(articles) != 220:
        raise SystemExit(f"Expected 220 articles, parsed {len(articles)}")
    empty = [a.number for a in articles if not a.clauses]
    if empty:
        raise SystemExit(f"Articles without text: {empty}")
    save_articles(articles, DATA / "articles.jsonl")
    manifest = {
        "document": "Văn bản hợp nhất 18/VBHN-VPQH (12/02/2026), Bộ luật Lao động 45/2019/QH14",
        "published": "Công báo số 131, 28/02/2026",
        "source_page": "https://congbao.chinhphu.vn/van-ban/van-ban-hop-nhat-so-18-vbhn-vpqh-468971.htm",
        "docx_sha256": hashlib.sha256(args.docx.read_bytes()).hexdigest(),
        "articles": len(articles), "clause_chunks": len(chunks(articles)),
        "chapters": len({a.chapter for a in articles}),
        "corpus_sha256": hashlib.sha256((DATA / "articles.jsonl").read_bytes()).hexdigest(),
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8", newline="\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
