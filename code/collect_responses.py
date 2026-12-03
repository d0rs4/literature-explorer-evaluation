#!/usr/bin/env python3
"""
Collect raw responses from the endpoint for every question in the test set.

For each question it calls BOTH routes:
  - /v1/chat/completions  (answer + contexts)
  - /v1/context           (contexts only)

Output: responses/raw_responses.jsonl  (one JSON object per line)
Also keeps the persistent cache in responses/cache.jsonl.

Usage:
    python code/collect_responses.py            # all questions, sequential (default)
    python code/collect_responses.py --limit 5  # first N only (for a smoke test)
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from query_endpoint import query, get_answer_text, get_contexts

BASE_DIR = Path(__file__).resolve().parent.parent
TESTSET_PATH = BASE_DIR / "testset" / "testset.json"
OUT_PATH = BASE_DIR / "responses" / "raw_responses.jsonl"


def load_testset():
    with TESTSET_PATH.open() as f:
        return json.load(f)["questions"]


def collect(limit=None, sleep=0.5):
    questions = load_testset()
    if limit:
        questions = questions[:limit]

    seen = set()
    if OUT_PATH.exists():
        for line in OUT_PATH.read_text().splitlines():
            try:
                seen.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                pass

    todo = [q for q in questions if q["id"] not in seen]
    print(f"{len(questions)} questions total, {len(todo)} to collect.")

    with OUT_PATH.open("a") as out:
        for i, q in enumerate(todo, 1):
            qid = q["id"]
            question = q["question"]
            print(f"[{i}/{len(todo)}] q{qid}: {question[:60]}...")

            chat_resp = query(question, route="chat")
            time.sleep(sleep)
            ctx_resp = query(question, route="context")

            row = {
                "id": qid,
                "question": question,
                "type": q["type"],
                "category": q["category"],
                "source_document": q["source_document"],
                "reference_answer": q.get("reference_answer"),
                "chat": chat_resp,
                "context": ctx_resp,
                "answer": get_answer_text(chat_resp) if chat_resp else None,
                "contexts": get_contexts(chat_resp) if chat_resp else [],
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            time.sleep(sleep)

    print(f"Done. Results in {OUT_PATH}")


if __name__ == "__main__":
    limit = None
    args = sys.argv[1:]
    if "--limit" in args:
        limit = int(args[args.index("--limit") + 1])
    collect(limit=limit)
