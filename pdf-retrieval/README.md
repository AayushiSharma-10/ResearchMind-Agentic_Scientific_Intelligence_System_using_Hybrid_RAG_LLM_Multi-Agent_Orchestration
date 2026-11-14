# ResearchMind PDF retrieval phase

This repository implements the scoped corpus pipeline: collect papers from arXiv in LLMs, RAG, information retrieval, and NLP; extract and clean PDF text; preserve paper metadata; build overlapping text chunks; and evaluate a BM25 baseline.

The collector uses arXiv categories `cs.CL`, `cs.IR`, and `cs.AI`, with a configurable 2020–2026 date range. It saves arXiv Atom metadata and PDF files under `data/raw/`. The API returns the newest matching records first; screen titles and abstracts for topical fit before treating a category-only pilot as a curated domain corpus. Collection is a separate command and is capped at 300 papers by default. The screenshot work does not include answer generation, agents, or a user interface.

## Setup

Use Python 3.11 or newer, then install the project dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

## Pipeline

```powershell
# Fetch up to 300 metadata records and PDFs from arXiv
python -m researchmind collect --limit 300

# Extract text, normalize it, and write metadata.jsonl and chunks.jsonl
python -m researchmind process

# Run the included small BM25 benchmark
python -m researchmind evaluate
```

The collector honors arXiv API pagination and download pacing. Use `--limit` to select a smaller pilot; no data is downloaded by `process` or `evaluate`.

## Outputs

- `data/raw/metadata.jsonl`: arXiv ID, title, authors, abstract, categories, publication date, DOI, and PDF location.
- `data/raw/pdf/`: downloaded source PDFs.
- `data/processed/papers.jsonl`: extracted and cleaned full text with metadata.
- `data/processed/chunks.jsonl`: overlapping chunks with stable paper and chunk identifiers.
- `data/evaluation/queries.json`: small manually labeled retrieval set.
- `data/evaluation/results.json`: per-query metrics and aggregate Recall@k, MRR, and nDCG@k.

The five-query relevance judgments are a smoke-check fixture built from papers in the pilot corpus. Questions closely echo the labeled paper titles, so perfect scores only confirm that the BM25 pipeline executes and retrieves those known items; they are not a meaningful comparative retrieval result. Expand and independently review the judgments before reporting experimental results.
