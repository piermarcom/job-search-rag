# Job Search RAG Pipeline

This project demonstrates an end-to-end RAG-style pipeline that parses unstructured job ads, interprets natural-language search queries, ranks jobs against those queries, and evaluates the interpretation against expected filters.

### What the pipeline does
- Loads datasets: taxonomy, unstructured and structured job ads, user queries, expected filters
- Structures job ads from raw text into fields (title, location, skills, etc.)
- Structures user queries into normalized filters (title, location, seniority, modality, skills)
- Ranks structured jobs against the filters and explains the ranking
- Evaluates the structured query output vs. expected filters

---

## Datasets and how they’re created

All datasets are generated locally from the two helper scripts below. You can regenerate them at any time.

- `taxonomy.csv` — Flat taxonomy of values for categories used as filters (job titles, locations, contract types, seniority levels, work modalities, skills)
  - Created by: `job_search_mock_data.py` (see function `save_dataset_to_files()`)
- `job_ads.csv` — 10 structured job ads with realistic fields
  - Created by: `job_search_mock_data.py`
- `search_queries.csv` — 10 natural-language queries with an `id` and a stringified JSON of expected filters
  - Created by: `job_search_mock_data.py`
- `expected_filters.csv` — Ground-truth mapping (one row per filter key/value per query)
  - Created by: `job_search_mock_data.py`
- `job_search_dataset.json` — Complete dataset (taxonomy, jobs, queries) in a single JSON
  - Created by: `job_search_mock_data.py`
- `unstructured_job_ads.csv` — 10 unstructured job ad texts that mimic real postings
  - Created by: `unstructured_job_ads.py` (see function `save_unstructured_job_ads()`)

Generate/re-generate datasets:

```bash
cd "<repo-root>/RAG Exercise"

# 1) Generate taxonomy, structured jobs, queries, and expected filters
python job_search_mock_data.py

# 2) Generate unstructured job ads
python unstructured_job_ads.py
```

You should see the CSV/JSON files appear in the project directory.

---

## How to run the pipeline end-to-end

The main entry point is `complete_rag_pipeline.py`. It supports two modes:

1) Mock mode (no external API calls, deterministic, runs anywhere)
```bash
cd "<repo-root>/RAG Exercise"
python complete_rag_pipeline.py --mock
```
This prints structured outputs, ranked results, and an evaluation score for sample queries.

2) Real LLM mode (uses OpenAI via LangChain)
```bash
export OPENAI_API_KEY="<your-key>"
cd "<repo-root>/RAG Exercise"
python complete_rag_pipeline.py
```
Notes:
- Model is selected with a small date-guard: `gpt-3.5-turbo` after 2024‑06‑12.
- If `OPENAI_API_KEY` is not set, the script automatically falls back to `--mock` behavior.

### Recommended environment
install from scratch:
  - Python 3.10–3.12 recommended
  - `pip install -r requirements.txt`
  - We pin `pydantic==1.10.13` for compatibility with the LangChain version used here.

---

## RAG approach used

This repository shows two related approaches:

1) In the notebook (`JobSearch-SimplestRAG.ipynb`):
   - Embeds `unstructured_job_ads.csv` with `HuggingFaceEmbeddings` (e.g., `all-MiniLM-L6-v2`)
   - Builds an in-memory vector index (`DocArrayInMemorySearch`) and a retriever
   - Uses a custom prompt + `RetrievalQA` chain to answer job-focused queries grounded on retrieved context

2) In the script (`complete_rag_pipeline.py`):
   - Focuses on structured parsing (ads and queries) and ranking
   - Uses taxonomy-guided prompts (or a deterministic mock) to normalize both inputs and queries
   - Ranks jobs by overlap and preference matching (title, location, seniority, modality, skills)
   - Evaluates query interpretation vs. ground truth filters

Both are RAG-style: they retrieve relevant context (taxonomy and/or job corpus) and generate answers grounded in that context. The script emphasizes structured interpretation and explainable ranking; the notebook demonstrates embedding-based retrieval.

---

## Expected outputs

When you run `complete_rag_pipeline.py`, you’ll see for sample queries:
- The structured filters parsed from the natural-language query
- The top-ranked jobs with a score (1–10) and brief reasons
- An evaluation JSON comparing parsed filters vs. expected filters

Tip: you can capture logs for sharing with:
```bash
python complete_rag_pipeline.py --mock | tee run.log
```

---

## Troubleshooting

- No API key set: the script prints a warning and proceeds in mock mode
- Import errors: ensure your environment is active (`source ~/venvs/langchain-env/bin/activate`) or `pip install -r requirements.txt`
- Paths with spaces: `cd "<repo-root>/RAG Exercise"` before running Python commands

---

## Files overview

- `complete_rag_pipeline.py` — End-to-end pipeline (mock or real-LLM)
- `job_search_mock_data.py` — Generates taxonomy, structured jobs, queries, expected filters, and JSON
- `unstructured_job_ads.py` — Generates unstructured job ads CSV
- `JobSearch-SimplestRAG.ipynb` — Minimal embedding-based RAG example
- `requirements.txt` — Dependencies (LangChain + utilities)
 - `Courses Notebooks/` — Notebooks from a RAG course (reference material)