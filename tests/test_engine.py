import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from vietrag.assistant import Assistant, GenerationError
from vietrag.citations import check
from vietrag.retrieval import BM25, fuse, rank
from vietrag.text import bigrams, expand

HITS = [{"id": "113.1", "text": "1. Người lao động được nghỉ 12 ngày làm việc."}, {"id": "110", "text": "Nghỉ ít nhất 12 giờ."}]


class TextTests(unittest.TestCase):
    def test_longest_phrase_wins_and_query_is_kept(self):
        text = expand("Bị đuổi việc thì sao?")
        self.assertTrue(text.startswith("Bị đuổi việc thì sao?"))
        self.assertIn("sa thải", text)
        self.assertNotIn("chấm dứt hợp đồng lao động", text)

    def test_no_match_leaves_query_unchanged(self):
        self.assertEqual(expand("Cách nấu phở"), "Cách nấu phở")

    def test_bigrams_normalize_unicode(self):
        self.assertEqual(bigrams("Hợp đồng"), bigrams("Hợp đồng"))


class RankingTests(unittest.TestCase):
    def test_bm25_prefers_the_matching_text(self):
        model = BM25(["nghỉ hằng năm", "tiền lương làm thêm giờ", "đình công"], "syllable")
        self.assertEqual(rank(model.scores("lương làm thêm"))[0], 1)
        self.assertEqual(model.scores("xyz").sum(), 0)

    def test_coverage_counts_unknown_words(self):
        model = BM25(["nghỉ hằng năm", "tiền lương"], "syllable")
        self.assertLess(model.coverage("tiền lương bitcoin", 1), model.coverage("tiền lương", 1))

    def test_fusion_rewards_agreement(self):
        import numpy as np
        self.assertEqual(rank(fuse([np.array([0, 1, 2]), np.array([1, 2, 0])]))[0], 1)


class CitationTests(unittest.TestCase):
    def test_supported_answer_passes(self):
        self.assertTrue(check("Bạn được nghỉ 12 ngày làm việc [Điều 113.1].", HITS).valid)
        self.assertTrue(check("Không tìm thấy quy định phù hợp.", HITS).valid)

    def test_wrong_number_invented_source_and_missing_citation_fail(self):
        self.assertFalse(check("Bạn được nghỉ 15 ngày [Điều 113.1].", HITS).valid)
        self.assertFalse(check("Bạn được nghỉ 12 ngày [Điều 999].", HITS).valid)
        self.assertFalse(check("Bạn được nghỉ 12 ngày.", HITS).valid)
        self.assertFalse(check("Đúng [Điều 110]. Câu này không có nguồn.", HITS).valid)

    def test_number_must_come_from_the_cited_clause(self):
        self.assertFalse(check("Nghỉ 1 lần [Điều 110].", HITS).valid)


class AssistantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assistant = Assistant()

    def ask(self, question, reply):
        def generator(*args):
            if isinstance(reply, Exception):
                raise reply
            return reply
        return Assistant(self.assistant.retriever, self.assistant.refusal, generator).ask(question, key="k")

    def test_quotes_the_right_clause_without_a_key(self):
        result = self.assistant.ask("Một năm được bao nhiêu ngày phép?")
        self.assertEqual((result["mode"], result["sources"][0]["article"]), ("extractive", 113))

    def test_refuses_question_outside_the_law(self):
        result = self.assistant.ask("Giá vàng hôm nay tăng hay giảm?")
        self.assertEqual((result["mode"], result["covered"]), ("refused", False))

    def test_refuses_nearby_topics_the_labor_code_does_not_cover(self):
        # Unemployment benefits are in the Employment Law, and cooking only shares words with home-based work.
        for question in ("Đóng bảo hiểm thất nghiệp bao lâu thì được nhận trợ cấp?", "Cách nấu phở tại nhà?"):
            self.assertEqual(self.assistant.ask(question)["mode"], "refused", question)

    def test_keeps_plain_questions_about_the_labor_code(self):
        for question in ("Lương lúc thử việc được trả bao nhiêu phần trăm?", "Một tuần làm việc tối đa bao nhiêu tiếng?"):
            self.assertNotEqual(self.assistant.ask(question)["mode"], "refused", question)

    def test_text_model_survives_a_save_and_load(self):
        import json
        import tempfile
        from dataclasses import asdict
        from pathlib import Path

        from vietrag.refusal import RefusalModel
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            path.write_text(json.dumps(asdict(self.assistant.refusal)), encoding="utf-8")
            loaded = RefusalModel.load(path)
        question = "Cách nấu phở tại nhà?"
        self.assertAlmostEqual(loaded.covers(self.assistant.retriever, question)[1],
                               self.assistant.refusal.covers(self.assistant.retriever, question)[1])

    def test_model_answer_is_used_only_when_citations_hold(self):
        question = "Một năm được bao nhiêu ngày phép?"
        source = self.assistant.ask(question)["sources"][0]["id"]
        good = self.ask(question, f"Bạn được nghỉ hằng năm [Điều {source}].")
        self.assertEqual(good["mode"], "generated")
        bad = self.ask(question, f"Bạn được nghỉ 99 ngày [Điều {source}].")
        self.assertEqual(bad["mode"], "extractive")
        self.assertNotIn("99 ngày", bad["answer"])

    def test_api_failure_falls_back_to_the_quote(self):
        result = self.ask("Một năm được bao nhiêu ngày phép?", GenerationError("LLM API trả về HTTP 429"))
        self.assertEqual(result["mode"], "extractive")
        self.assertIn("429", result["warnings"][0])


class ApiTests(unittest.TestCase):
    def test_endpoints(self):
        import api
        with patch.dict(os.environ, {"LLM_API_KEY": ""}), TestClient(api.app) as client:
            self.assertEqual(client.get("/health").json()["articles"], 220)
            self.assertEqual(client.post("/ask", json={"question": "Đi làm ngày Tết tính lương thế nào?"}).status_code, 200)
            self.assertEqual(client.post("/ask", json={"question": " "}).status_code, 422)
            self.assertEqual(client.get("/articles/113").json()["title"], "Nghỉ hằng năm")
            self.assertEqual(client.get("/articles/221").status_code, 404)


if __name__ == "__main__":
    unittest.main()
