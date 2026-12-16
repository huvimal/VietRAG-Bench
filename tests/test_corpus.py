import hashlib
import json
import unittest

from vietrag.corpus import DATA, chunks, clean, load_articles, parse


class ParserTests(unittest.TestCase):
    def test_quoted_headings_from_other_laws_are_not_articles(self):
        articles = parse(["Chương I", "QUY ĐỊNH CHUNG", "Điều 1. Một", "1. Nội dung a.", "Điều 32. Trích luật khác",
                          "Điều 2. Hai", "Nội dung hai."])
        self.assertEqual([a.number for a in articles], [1, 2])
        self.assertIn("Điều 32", articles[0].text)

    def test_inserted_clause_number_and_chapter(self):
        articles = parse(["Chương I", "QUY ĐỊNH", "CHUNG", "Điều 1. Một", "Mở đầu:", "1. A.", "a) ý a", "2. B.", "2a. C.", "3. D."])
        self.assertEqual([c["clause"] for c in articles[0].clauses], [None, "1", "2", "2a", "3"])
        self.assertIn("ý a", articles[0].clauses[1]["text"])
        self.assertEqual(articles[0].chapter, "Chương I. QUY ĐỊNH CHUNG")


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.articles = load_articles()

    def test_complete_and_matches_manifest(self):
        manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual([a.number for a in self.articles], list(range(1, 221)))
        self.assertEqual(hashlib.sha256((DATA / "articles.jsonl").read_bytes()).hexdigest(), manifest["corpus_sha256"])

    def test_footnote_marker_does_not_hide_the_maternity_clause(self):
        self.assertEqual([c["clause"] for c in self.articles[138].clauses], ["1", "2", "3", "4", "5"])

    def test_chunk_ids_are_unique(self):
        ids = [c["id"] for c in chunks(self.articles)]
        self.assertEqual(len(ids), len(set(ids)))

    def test_every_question_has_real_evidence(self):
        for line in (DATA / "questions.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["answerable"]:
                self.assertIn(clean(row["evidence"]), clean(self.articles[row["article"] - 1].text), row["id"])


if __name__ == "__main__":
    unittest.main()
