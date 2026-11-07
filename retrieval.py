from core import bm25, reciprocal_rank_fusion


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.model = None
        self.vectors = None

    def search(self, query, method='BM25', k=3):
        lexical = bm25(query, self.chunks)
        ranking = lexical
        if method != 'BM25' and self.chunks:
            if self.model is None:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer('intfloat/multilingual-e5-small')
                self.vectors = self.model.encode(
                    ['passage: ' + c['text'] for c in self.chunks], normalize_embeddings=True)
            vector = self.model.encode('query: ' + query, normalize_embeddings=True)
            similarity = self.vectors @ vector
            semantic = sorted(enumerate(similarity.tolist()), key=lambda x: (-x[1], x[0]))
            # Equal rank windows for fusion. Scores from different methods are not calibrated probabilities.
            ranking = semantic if method == 'Vector' else reciprocal_rank_fusion([lexical[:20], semantic[:20]])
        return [{**self.chunks[i], 'score': float(score)} for i, score in ranking[:k]]
