# LiteratureExplorer RAG Evaluation

Evaluation of the **LiteratureExplorer** retrieval-augmented generation (RAG) endpoint for XYZ Inc.
Built for the AI Engineering (IC00BD87-3002) Assignment 2.

The endpoint is a knowledge base over ~180 scientific articles on AI Engineering.
This repository evaluates it in two ways:

1. **Ragas evaluation of the outputs** (retrieval + generation quality), using Lehmus AI models as judge.
2. **System tests** (latency, error handling, coverage, consistency) via black-box API calls.

## Project structure

```
rag-evaluation/
├── .env                     # secret keys (NOT committed)
├── .gitignore
├── requirements.txt
├── README.md
├── documents.json           # the document list (from the shared Google Sheet)
├── testset/
│   └── testset.json         # the evaluation test set (48 questions)
├── code/
│   ├── query_endpoint.py    # query the endpoint + cache responses
│   ├── collect_responses.py # query both routes for all test questions
│   ├── run_ragas.py         # Ragas metric computation
│   ├── system_tests.py      # latency / errors / consistency / coverage
│   └── analyze_results.py   # local retrieval/refusal/coverage analysis
└── responses/
    └── raw_responses.jsonl  # raw endpoint responses for all test questions
```

## Setup

Use Python 3.11–3.13 (3.14/3.15 can fail to build some dependencies such as
`zstandard`). The script below uses `uv` for speed; plain `pip` works too.

```bash
cd rag-evaluation
uv venv --python 3.13 .venv      # or: python3.13 -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt   # or: pip install -r requirements.txt
```

The `.env` file (already present locally, never committed) contains:

```
ENDPOINT_BASE_URL=...   # the system under test
ENDPOINT_API_KEY=...
LEHMUS_BASE_URL=...     # judge / embedding models (VPN required)
LEHMUS_API_KEY=...
LEHMUS_SMALL_MODEL=...
LEHMUS_LARGE_MODEL=...
LEHMUS_EMBEDDING_MODEL=...
```

## How to run the evaluation

### 1. Collect responses from the endpoint (reachable from anywhere)

```bash
python code/collect_responses.py            # all 48 questions (both routes)
python code/collect_responses.py --limit 5  # smoke test on the first 5
```

This writes `responses/raw_responses.jsonl` and caches every response in
`responses/cache.jsonl`, so re-running never re-requests the endpoint.

### 2. Run the Ragas evaluation (VPN required)

```bash
python code/run_ragas.py                # small judge model (Gemma 26B)
python code/run_ragas.py --model large  # large judge model (GPT OSS 120B)
```

Output: `responses/ragas_results.csv` / `.json` (scores per question + per type).

### 3. Run the system tests (reachable from anywhere)

```bash
python code/system_tests.py latency      # median + p95 latency
python code/system_tests.py errors       # error handling (bad key, bad JSON, ...)
python code/system_tests.py consistency  # same question asked 3 times
python code/system_tests.py coverage     # which source docs were retrieved
python code/analyze_results.py           # local analysis (hit rate, refusal, coverage)
```

## Notes on API usage rules

- The endpoint is queried **sequentially** (at most a few requests in flight).
- On HTTP 429/502 the client waits with a backoff before retrying.
- All responses are cached; total endpoint requests stay well under 1,000.
- The Lehmus judge/embedding models require the university VPN and have no
  fixed request limit, but `run_ragas.py` caps parallelism (`max_workers=4`).

## Test set design

`testset/testset.json` contains 48 questions of seven types, so the set is not
biased toward questions the system finds easy:

| Type | Count | What it stresses |
|---|---|---|
| factual_single | 10 | basic single-document retrieval |
| definitional | 11 | baseline answer quality |
| multi_hop | 6 | combining two+ documents |
| comparison | 4 | cross-document reasoning |
| quantitative | 6 | precise numbers (LLMs often get these wrong) |
| negated | 3 | tricky/yes-no phrasing |
| out_of_scope | 5 | hallucination / refusal behavior |

Each question records its `type`, `category`, `source_document`, and a
`reference_answer` (authored from the source papers) where applicable.
Out-of-scope questions have `reference_answer: null` and an `expected_behavior`.
