# VietRAG Bench

Vietnamese document retrieval and optional LLM answering with source/page references.
Local learning prototype by Huni. Not a verified factual-answering service.

## Setup (Python 3.11)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
```
BM25 requires no downloaded model. Vector/Hybrid download intfloat/multilingual-e5-small
on first use. This needs network access, storage, and additional memory.
Optional Groq key is entered in the sidebar, never written by this app to disk.
GROQ_MODEL can override the default model if unavailable. API use may incur costs/limits.
Retrieved text is sent to Groq only when generating an answer.

## Workflow
Upload distinct-name text PDFs or UTF-8 TXT, select BM25/Vector/Hybrid, ask a question,
inspect retrieved chunks, optionally generate an answer and manually check citations.
PDF references use physical page numbers, not printed page labels. TXT uses page 1.
Scanned PDFs need OCR, which is not implemented. Documents remain in session memory.

## Evaluation
```powershell
python -m unittest discover -s tests -v
python evaluate.py --method BM25 --split dev --k 3
python evaluate.py --method Vector --split dev --k 3
python evaluate.py --method Hybrid --split dev --k 3
```
The provided four examples are smoke tests on ONE synthetic page; scores do not measure
general quality. evaluate.py currently benchmarks only the bundled demo corpus.
Extend corpus loading and create 50+ separately labeled questions before claiming results.
Keep development/test questions separate; tune only on development data.
Page Recall@k measures unique gold pages retrieved; MRR@k measures the first relevant chunk's rank.
They do not measure answer correctness, citation support, or abstention quality.
Review unanswerable questions manually and record false answers and correct abstentions.

## Architecture
- core.py: chunking, BM25, reciprocal-rank fusion, retrieval metrics.
- retrieval.py: BM25, multilingual E5 embeddings, Hybrid (RRF over top-20 lists).
- generation.py: optional Groq API call using retrieved context.
- app.py: upload, document extraction, retrieval and source display.
- evaluate.py: reproducible smoke evaluation on bundled synthetic data.

## Limitations
No OCR, database, authentication, automatic citation validation, or production deployment.
Word-based Vietnamese tokenization is a baseline. Similarity scores are not probabilities
and cannot establish that a question is answerable. Prompt instructions do not eliminate
prompt injection or hallucinations. Model-supplied citations require human review.
Initial model loading affects latency. No model-quality results are claimed.
Dependencies use bounded ranges; record tested versions before releasing.

## Portfolio next steps
Add public or self-created multi-page documents and provenance/license metadata.
Label gold source pages and reference answers, benchmark retrieval, then review generated
answers using HuniEval. Publish sample sizes, configurations, failures, and limitations.
