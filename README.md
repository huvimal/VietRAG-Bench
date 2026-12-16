# VietRAG Bench

Ask a question about Vietnam's Labor Code in everyday Vietnamese and get the clause that applies. The repo also measures how well each retrieval method finds that clause.

![Demo](docs/demo.png)

## Results

60 held-out test questions, 690 clauses from 220 articles:

| Retrieval | Right article in top 5 | Answering clause in top 5 | MRR@10 |
| --- | ---: | ---: | ---: |
| BM25, plain syllables | 73.3% | 63.3% | 0.551 |
| BM25, segmented words (underthesea) | 68.3% | 53.3% | 0.489 |
| Dense LSA | 68.3% | 61.7% | 0.535 |
| **BM25 bigrams + glossary (used by the app)** | **85.0%** | **76.7%** | **0.675** |

What I learned from the comparison:

- **The vocabulary gap is the main problem.** People say "tăng ca", the law says "làm thêm giờ". A glossary of about 50 phrases helped more than changing the search algorithm.
- **Word segmentation did not help on its own.** It did worse than plain syllables until the glossary was added.
- **The app uses the setup that won on the development questions.** Two other setups scored slightly higher on some test metrics. I did not switch, because that would mean tuning on the test set.

With 60 questions the uncertainty is wide: the 95% interval for 85.0% is 75.0% to 93.3%. All numbers, all configurations and every missed question are in [reports/retrieval.md](reports/retrieval.md).

## How it works

```mermaid
flowchart LR
    Q[Question] --> G[Add legal terms]
    G --> S[Search 690 clauses]
    S --> C{Covered by the law?}
    C -- no --> N[Say so, show nearest articles]
    C -- yes --> K{LLM key set?}
    K -- no --> X[Quote the closest clause]
    K -- yes --> L[LLM writes a cited answer]
    L --> V{Citations and numbers check out?}
    V -- yes --> A[Show the answer]
    V -- no --> X
```

- **Parsing** follows the structure of the law (chapter, article, clause). It handles inserted clauses such as "8a" and removes footnote markers, which had been hiding the maternity leave clause.
- **Citation check** rejects an LLM answer if a sentence has no citation, cites a clause that was not supplied, or contains a number that is not in the cited clause.
- **Quality floor** in CI fails a pull request if development scores drop below [reports/floor.json](reports/floor.json).

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py            # web demo
uvicorn api:app --port 8502     # API, docs at /docs
```

Or with Docker: `docker build -t vietrag . && docker run -p 8502:8502 vietrag`

No key is needed. To let an LLM write the answers, set `LLM_API_KEY`. The default endpoint is Groq; change it with `LLM_BASE_URL` and `LLM_MODEL`.

Tests and benchmark:

```bash
pip install -r requirements-dev.txt
python -m unittest discover -s tests
python -m vietrag.evaluate
```

`python -m vietrag.evaluate --e5` also measures multilingual E5 embeddings (needs `requirements-e5.txt`). I have not published E5 numbers yet.

## Data

- **Law:** consolidated text 18/VBHN-VPQH (12 February 2026), published in [Công báo](https://congbao.chinhphu.vn/van-ban/van-ban-hop-nhat-so-18-vbhn-vpqh-468971.htm). Checksums are in [manifest.json](data/labor_code/manifest.json). I got the DOCX through a [public mirror](https://github.com/ThuanTran260/RAG) and parsed it independently.
- **Questions:** 120, of which 100 are answerable. Each answerable question stores a phrase that must appear in its source clause, and a test enforces this. The dev/test split was fixed before the first experiment.

## Limits

- The questions were drafted with AI assistance and have not been reviewed by a lawyer. The same author wrote the questions and the glossary, so the glossary gain may be optimistic for real users.
- Each question has one expected article, although other articles can also be relevant.
- Detecting out-of-scope questions is weak: 8 of 12 test questions outside the law were refused, and 6 of 60 valid ones were refused by mistake. "How do I cook phở at home?" still matches the article on home-based work.
- The closest clause is the answering clause for only 45% of test questions, which is why the app always shows several.
- LLM answer quality has not been measured. The citation check is mechanical and does not prove that a clause supports a sentence.
- The corpus is one law. Decrees, social insurance and tax rules are not included. This is a lookup tool, not legal advice.

The earlier "upload your own PDF" prototype is still available as `upload_app.py` (needs `sentence-transformers` for vector search).
