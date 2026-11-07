import argparse
import json
from pathlib import Path
from core import chunk_pages, page_metrics
from retrieval import Retriever

parser = argparse.ArgumentParser()
parser.add_argument('--method', choices=['BM25', 'Vector', 'Hybrid'], default='BM25')
parser.add_argument('--split', choices=['dev', 'test'], default='dev')
parser.add_argument('--k', type=int, default=3)
args = parser.parse_args()
if args.k < 1:
    parser.error('k must be positive')
root = Path(__file__).parent
retriever = Retriever(chunk_pages([{'source': 'demo.txt', 'page': 1,
                                   'text': (root / 'data/demo.txt').read_text(encoding='utf-8')}]))
rows = []
for case in json.loads((root / 'data/eval.json').read_text(encoding='utf-8')):
    if case['split'] == args.split and case['answerable']:
        hits = retriever.search(case['question'], args.method, args.k)
        rows.append({'id': case['id'], **page_metrics(hits, case['gold_pages'])})
report = {'method': args.method, 'split': args.split, 'k': args.k, 'n': len(rows),
          'mean_page_recall_at_k': sum(r['page_recall'] for r in rows) / len(rows) if rows else None,
          'mrr_at_k': sum(r['reciprocal_rank'] for r in rows) / len(rows) if rows else None,
          'rows': rows, 'note': 'Tiny single-page smoke dataset, not a meaningful benchmark. Unanswerable cases need separate human answer review.'}
print(json.dumps(report, ensure_ascii=False, indent=2))
