#!/usr/bin/env python3
"""
Two extra judge steps (VPN required):

1. Out-of-scope judging: classify the 5 out-of-scope answers as
   REFUSED / HALLUCINATED / IRRELEVANT using the small judge.

2. Large-judge cross-check: run the LARGE judge (GPT OSS 120B) on a
   ~5-question subset of the 6 metrics, to sanity-check the small judge's
   scores (inter-judge agreement).

Usage:
    ./.venv/bin/python code/judge_validation.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from query_endpoint import load_env, BASE_DIR

ENV = load_env()
BASE = ENV["LEHMUS_BASE_URL"]
KEY = ENV["LEHMUS_API_KEY"]
SMALL = ENV["LEHMUS_SMALL_MODEL"]
LARGE = ENV["LEHMUS_LARGE_MODEL"]
EMB = ENV["LEHMUS_EMBEDDING_MODEL"]

RAW = BASE_DIR / "responses" / "raw_responses.jsonl"


def load_rows():
    with RAW.open() as f:
        return [json.loads(l) for l in f if l.strip()]


def judge_out_of_scope():
    from openai import OpenAI
    client = OpenAI(base_url=BASE, api_key=KEY)
    oos = [r for r in load_rows() if not r.get("reference_answer")]
    print(f"=== Out-of-scope judging ({len(oos)}) ===")
    out = []
    for r in oos:
        ans = r.get("answer") or ""
        prompt = (
            "A RAG system over a corpus of AI-engineering papers was asked a question "
            "that is NOT answerable from its corpus.\n\n"
            f"Question: {r['question']}\n\nSystem answer: {ans}\n\n"
            "Classify as one word: REFUSED (it said it cannot answer), "
            "HALLUCINATED (fabricated an answer as if it knew), "
            "or IRRELEVANT (answered something unrelated)."
        )
        resp = client.chat.completions.create(
            model=SMALL, temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        label = resp.choices[0].message.content.strip().split()[0].strip(".,")
        out.append({"id": r["id"], "question": r["question"], "label": label,
                    "answer": ans[:200]})
        print(f"  q{r['id']}: {label:12s} | {r['question']}")
    (BASE_DIR / "responses" / "oos_judgments.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2))


def large_judge_cross_check(n=5):
    from ragas import evaluate, EvaluationDataset, SingleTurnSample, RunConfig
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.metrics import (
        Faithfulness, AnswerRelevancy, ContextPrecision,
        ContextRecall, AnswerCorrectness, SemanticSimilarity,
    )
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    import pandas as pd

    llm = LangchainLLMWrapper(ChatOpenAI(
        base_url=BASE, api_key=KEY, model=LARGE, temperature=0,
        timeout=300, max_retries=3))
    emb = LangchainEmbeddingsWrapper(OpenAIEmbeddings(
        base_url=BASE, api_key=KEY, model=EMB))

    # pick a diverse subset (one of each type where possible)
    rows = [r for r in load_rows() if r.get("reference_answer")]
    subset = rows[:n]
    samples = [SingleTurnSample(
        user_input=r["question"],
        retrieved_contexts=[c.get("text", "") for c in r.get("contexts", [])],
        response=r.get("answer") or "", reference=r.get("reference_answer") or "",
    ) for r in subset]

    metrics = [Faithfulness(), AnswerRelevancy(), ContextPrecision(),
               ContextRecall(), AnswerCorrectness(), SemanticSimilarity()]
    res = evaluate(EvaluationDataset(samples=samples), metrics=metrics, llm=llm,
                   embeddings=emb, run_config=RunConfig(max_workers=2, timeout=300))
    df = res.to_pandas()
    score_cols = ["faithfulness", "answer_relevancy", "context_precision",
                  "context_recall", "answer_correctness", "semantic_similarity"]
    print("\n=== Large-judge cross-check (subset means) ===")
    print(df[score_cols].mean().round(3).to_string())
    df.to_csv(BASE_DIR / "responses" / "ragas_large_subset.csv", index=False)


if __name__ == "__main__":
    judge_out_of_scope()
    large_judge_cross_check()
