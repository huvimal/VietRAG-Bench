"""Page-preserving chunking and transparent retrieval baselines."""
import math
import re
import unicodedata
from collections import Counter


def tokens(text):
    return re.findall(r'\w+', unicodedata.normalize('NFC', text).lower())


def chunk_pages(pages, size=180, overlap=30):
    if not 0 <= overlap < size:
        raise ValueError('Require 0 <= overlap < size')
    chunks = []
    for page in pages:
        words = page['text'].split()
        start = 0
        while start < len(words):
            chunks.append({'id': f"{page['source']}::p{page['page']}::w{start}",
                           'source': page['source'], 'page': page['page'],
                           'text': ' '.join(words[start:start + size])})
            if start + size >= len(words):
                break
            start += size - overlap
    return chunks


def bm25(query, chunks):
    docs = [Counter(tokens(c['text'])) for c in chunks]
    if not docs:
        return []
    lengths = [sum(d.values()) for d in docs]
    average = sum(lengths) / len(docs) or 1
    scores = [0.0] * len(docs)
    for term in set(tokens(query)):
        frequency = sum(term in d for d in docs)
        idf = math.log(1 + (len(docs) - frequency + .5) / (frequency + .5))
        for i, doc in enumerate(docs):
            count = doc[term]
            if count:
                scores[i] += idf * count * 2.5 / (count + 1.5 * (.25 + .75 * lengths[i] / average))
    return sorted(((i, s) for i, s in enumerate(scores) if s > 0), key=lambda x: (-x[1], x[0]))


def reciprocal_rank_fusion(rankings, constant=60):
    scores = {}
    for ranking in rankings:
        for rank, (index, _) in enumerate(ranking, 1):
            scores[index] = scores.get(index, 0) + 1 / (constant + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def page_metrics(results, gold_pages):
    """Gold pages are (source, 1-based page); duplicates don't inflate recall."""
    gold = {tuple(p) for p in gold_pages}
    if not gold:
        raise ValueError('Unanswerable examples need separate abstention evaluation')
    retrieved = [(r['source'], r['page']) for r in results]
    recall = len(set(retrieved) & gold) / len(gold)
    reciprocal = next((1 / rank for rank, page in enumerate(retrieved, 1) if page in gold), 0)
    return {'page_recall': recall, 'reciprocal_rank': reciprocal}
