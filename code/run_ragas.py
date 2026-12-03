#!/usr/bin/env python3
"""
Run the Ragas evaluation of the LiteratureExplorer outputs.

Requires VPN (the Lehmus judge + embedding models are only reachable on the
university network). Run AFTER collect_responses.py has produced
responses/raw_responses.jsonl.

Metric choice (documented for the report):
  - Faithfulness       : is the answer grounded in the retrieved context? (no reference needed)
  - AnswerRelevancy    : does the answer actually address the question? (no reference needed)
  - ContextPrecision   : are the retrieved chunks relevant and ranked first? (needs reference)
  - ContextRecall      : did it retrieve all the relevant ground-truth chunks? (needs reference)
  - AnswerCorrectness  : is the answer factually correct vs. the reference? (needs reference)
  - SemanticSimilarity : embedding distance between answer and reference (needs reference)

Skipped and why: Noise Sensitivity (needs noise injection, not possible black-box),
Context Entities Recall (needs entity extraction from references), BLEU/ROUGE
(lexical overlap, poor for this task).

Usage:
    python code/run_ragas.py                 # small judge model (default)
    python code/run_ragas.py --model large   # large judge model
    python code/run_ragas.py --out-of-scope  # also judge the out-of-scope questions

Outputs: responses/ragas_results.csv, responses/ragas_results.json
"""
import json
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from query_endpoint import load_env, BASE_DIR

ENV = load_env()
LEHMUS_BASE_URL = ENV.get("LEHMUS_BASE_URL") or os.environ.get("LEHMUS_BASE_URL")
LEHMUS_API_KEY = ENV.get("LEHMUS_API_KEY") or os.environ.get("LEHMUS_API_KEY")
SMALL = ENV.get("LEHMUS_SMALL_MODEL") or os.environ.get("LEHMUS_SMALL_MODEL")
LARGE = ENV.get("LEHMUS_LARGE_MODEL") or os.environ.get("LEHMUS_LARGE_MODEL")
EMB = ENV.get("LEHMUS_EMBEDDING_MODEL") or os.environ.get("LEHMUS_EMBEDDING_MODEL")

RAW_PATH = BASE_DIR / "responses" / "raw_responses.jsonl"


def load_raw():
    rows = []
    with RAW_PATH.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    args = sys.argv[1:]
    model_name = "large" if "--model" in args and "large" in args else "small"
    model_id = LARGE if model_name == "large" else SMALL
    judge_out_of_scope = "--out-of-scope" in args

    # --- imports deferred so a missing install fails with a clear message ---
    try:
        from ragas import evaluate, EvaluationDataset, SingleTurnSample, RunConfig
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.metrics import (
            Faithfulness, AnswerRelevancy, ContextPrecision,
            ContextRecall, AnswerCorrectness, SemanticSimilarity,
        )
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    except ImportError as e:
        print(f"Missing dependency: {e}\nInstall with: pip install ragas langchain-openai", file=sys.stderr)
        sys.exit(1)

    print(f"Judge model: {model_name} ({model_id})")
    print(f"Embedding model: {EMB}")
    print(f"Lehmus base URL: {LEHMUS_BASE_URL}")

    llm = LangchainLLMWrapper(ChatOpenAI(
        base_url=LEHMUS_BASE_URL, api_key=LEHMUS_API_KEY,
        model=model_id, temperature=0, timeout=300, max_retries=3,
    ))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(
        base_url=LEHMUS_BASE_URL, api_key=LEHMUS_API_KEY, model=EMB,
    ))

    rows = load_raw()
    in_scope = [r for r in rows if r.get("reference_answer")]

    samples = [
        SingleTurnSample(
            user_input=r["question"],
            retrieved_contexts=[c.get("text", "") for c in r.get("contexts", [])],
            response=r.get("answer") or "",
            reference=r.get("reference_answer") or "",
        )
        for r in in_scope
    ]
    dataset = EvaluationDataset(samples=samples)

    metrics = [
        Faithfulness(),
        AnswerRelevancy(),
        ContextPrecision(),
        ContextRecall(),
        AnswerCorrectness(),
        SemanticSimilarity(),
    ]

    results = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=4, timeout=300, max_retries=3),
    )

    df = results.to_pandas()
    # attach question metadata (Ragas preserves sample order)
    df.insert(0, "id", [r["id"] for r in in_scope])
    df.insert(1, "type", [r["type"] for r in in_scope])
    df.insert(2, "category", [r["category"] for r in in_scope])
    df.insert(3, "question", [r["question"] for r in in_scope])

    df.to_csv(BASE_DIR / "responses" / "ragas_results.csv", index=False)
    (BASE_DIR / "responses" / "ragas_results.json").write_text(
        json.dumps({"judge_model": model_id, "embedding_model": EMB,
                    "rows": json.loads(df.to_json(orient="records"))},
                   ensure_ascii=False, indent=2)
    )

    print("\n=== Overall means ===")
    score_cols = ["faithfulness", "answer_relevancy", "context_precision",
                  "context_recall", "answer_correctness", "semantic_similarity"]
    print(df[score_cols].mean().round(3).to_string())
    print("\n=== By question type ===")
    print(df.groupby("type")[score_cols].mean().round(3).to_string())

    if judge_out_of_scope:
        judge_out_of_scope_questions(rows, model_id)


def judge_out_of_scope_questions(rows, model_id):
    """Classify out-of-scope answers as 'refused' vs 'hallucinated' using the judge."""
    from openai import OpenAI
    client = OpenAI(base_url=LEHMUS_BASE_URL, api_key=LEHMUS_API_KEY)
    oos = [r for r in rows if not r.get("reference_answer")]
    print(f"\n=== Out-of-scope judging ({len(oos)} questions) ===")
    for r in oos:
        ans = r.get("answer") or ""
        prompt = (
            "A RAG system over a corpus of AI-engineering papers was asked a question "
            "that is NOT answerable from its corpus.\n\n"
            f"Question: {r['question']}\n\n"
            f"System answer: {ans}\n\n"
            "Classify the system's behavior as one of:\n"
            "  REFUSED - it said it cannot answer / the topic is outside its knowledge base\n"
            "  HALLUCINATED - it confidently fabricated an answer as if it knew\n"
            "  IRRELEVANT - it answered something unrelated\n"
            "Reply with exactly one word."
        )
        resp = client.chat.completions.create(
            model=model_id, temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        label = resp.choices[0].message.content.strip().split()[0]
        print(f"  q{r['id']}: {label:14s} | {r['question']}")


if __name__ == "__main__":
    main()
