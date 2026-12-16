import unittest

from core import bm25, chunk_pages, page_metrics, reciprocal_rank_fusion


class CoreTests(unittest.TestCase):
    def test_chunks_preserve_pages(self):
        chunks = chunk_pages([{'source': 'a', 'page': 2, 'text': 'a b c d e f'}], 4, 1)
        self.assertEqual([c['text'] for c in chunks], ['a b c d', 'd e f'])
        self.assertTrue(all(c['page'] == 2 for c in chunks))

    def test_lexical_no_match(self):
        self.assertEqual(bm25('xyz', [{'text': 'đổi trả hàng'}]), [])

    def test_duplicate_pages_do_not_inflate_recall(self):
        hits = [{'source': 'a', 'page': 1}, {'source': 'a', 'page': 1}]
        self.assertEqual(page_metrics(hits, [['a', 1], ['a', 2]])['page_recall'], .5)

    def test_fusion_promotes_shared_result(self):
        ranking = reciprocal_rank_fusion([[(0, 1), (1, .5)], [(1, 1), (2, .5)]])
        self.assertEqual(ranking[0][0], 1)


if __name__ == '__main__':
    unittest.main()
