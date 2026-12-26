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
| BM25 bigrams + glossary (default, no download) | 85.0% | 76.7% | 0.675 |
| Multilingual E5-small alone | 78.3% | 75.0% | 0.635 |
| **BM25 bigrams + glossary + E5 (`RETRIEVER=e5`)** | **86.7%** | **83.3%** | **0.777** |

What I learned from the comparison:

- **The vocabulary gap is the main problem.** People say "tăng ca", the law says "làm thêm giờ". A glossary of 49 phrases helped more than changing the search algorithm. I wrote about it in ["Users and laws speak different Vietnamese"](https://dev.to/huvimal/users-and-laws-speak-different-vietnamese-what-fixed-retrieval-in-my-labor-code-qa-project-2o8i).
- **Word segmentation did not help on its own.** It did worse than plain syllables until the glossary was added.
- **Embeddings mostly improve the order.** Adding E5 puts the right article first for 70.0% of questions instead of 53.3%, while the top-5 rate barely moves.
- **Both app modes won on the development questions** within their own comparison. I did not pick them by test score.

With 60 questions the uncertainty is wide: the 95% interval is 75.0% to 93.3% for the default and 78.3% to 95.0% for the E5 mode. All configurations and every missed question are in [reports/retrieval.md](reports/retrieval.md) and [reports/retrieval-e5.md](reports/retrieval-e5.md). The E5 run was made on a GitHub Actions runner.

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
- **Refusal** averages two small models fitted on dev questions: one reads retrieval scores, one reads the question's own wording, which catches nearby topics such as unemployment benefits that share words with the law.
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

For the more accurate mode, `pip install -r requirements-e5.txt` and set `RETRIEVER=e5`. The first start downloads the model (about 470 MB). `python -m vietrag.evaluate --e5` reproduces its numbers, and the label `benchmark-e5` on a pull request runs the same benchmark in CI.

## Data

- **Law:** consolidated text 18/VBHN-VPQH (12 February 2026), published in [Công báo](https://congbao.chinhphu.vn/van-ban/van-ban-hop-nhat-so-18-vbhn-vpqh-468971.htm). Checksums are in [manifest.json](data/labor_code/manifest.json). I got the DOCX through a [public mirror](https://github.com/ThuanTran260/RAG) and parsed it independently.
- **Questions:** 120, of which 100 are answerable. Each answerable question stores a phrase that must appear in its source clause, and a test enforces this. The dev/test split was fixed before the first experiment.

## Limits

- The questions were drafted with AI assistance and have not been reviewed by a lawyer.
- I wrote the glossary after reading the misses on both the dev and the test questions, so the test results for the glossary configurations are not a clean held-out measurement and are likely optimistic. A fair number needs new questions written by someone else.
- Each question has one expected article, although other articles can also be relevant.
- Detecting out-of-scope questions is better but rests on little data: the default mode refuses 11 of 12 test questions outside the law (previously 8) and wrongly refuses 1 of 60 valid ones (previously 6). Only 12 outside questions were tested, and the same author wrote all of them. See [reports/refusal.md](reports/refusal.md).
- In the default mode the closest clause is the answering clause for only 45% of test questions (62% with E5), which is why the app always shows several.
- LLM answer quality has not been measured. The citation check is mechanical and does not prove that a clause supports a sentence.
- The corpus is one law. Decrees, social insurance and tax rules are not included. This is a lookup tool, not legal advice.

The earlier "upload your own PDF" prototype is still available as `upload_app.py` (needs `sentence-transformers` for vector search).
