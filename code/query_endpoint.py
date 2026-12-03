#!/usr/bin/env python3
"""
Query the LiteratureExplorer endpoint and cache responses to disk.

Usage:
    python code/query_endpoint.py "What is RAG?"            # full answer
    python code/query_endpoint.py --context "What is RAG?"  # retrieval only
    python code/query_endpoint.py --file testset/questions.json  # batch

Caches every response in responses/cache.jsonl keyed by (route, question),
so re-running never re-requests the endpoint.
"""
import json
import os
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_PATH = BASE_DIR / "responses" / "cache.jsonl"


def load_env(path=BASE_DIR / ".env"):
    """Load KEY=VALUE pairs from a .env file (no external deps)."""
    env = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


ENV = load_env()
BASE_URL = ENV.get("ENDPOINT_BASE_URL") or os.environ.get("ENDPOINT_BASE_URL")
API_KEY = ENV.get("ENDPOINT_API_KEY") or os.environ.get("ENDPOINT_API_KEY")


def _load_cache():
    cache = {}
    if CACHE_PATH.exists():
        for line in CACHE_PATH.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                cache[(row["route"], row["question"])] = row["response"]
            except (json.JSONDecodeError, KeyError):
                continue
    return cache


def _append_cache(route, question, response):
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_PATH.open("a") as f:
        f.write(json.dumps({"route": route, "question": question,
                            "response": response}) + "\n")


def _post(path, payload, timeout=120):
    url = BASE_URL.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Authorization": f"Bearer {API_KEY}",
                 "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _with_retry(path, payload, retries=4):
    """Retry on 429/502 with a backoff, per the assignment rules."""
    for attempt in range(retries):
        try:
            return _post(path, payload)
        except urllib.error.HTTPError as e:
            if e.code in (429, 502) and attempt < retries - 1:
                wait = 3 * (attempt + 1)
                print(f"  HTTP {e.code}, waiting {wait}s...", file=sys.stderr)
                time.sleep(wait)
            else:
                raise
    return None


def query(question, route="chat", use_cache=True, retries=4):
    """
    Query the endpoint. route is 'chat' (/v1/chat/completions) or
    'context' (/v1/context). Returns the parsed JSON response.
    """
    question = question.strip()
    if use_cache:
        cache = _load_cache()
        if (route, question) in cache:
            return cache[(route, question)]

    if route == "chat":
        payload = {"messages": [{"role": "user", "content": question}]}
        path = "/v1/chat/completions"
    else:
        payload = {"query": question}
        path = "/v1/context"

    resp = _with_retry(path, payload, retries)
    if use_cache and resp is not None:
        _append_cache(route, question, resp)
    return resp


def get_answer_text(resp):
    """Extract the generated answer from a chat response."""
    try:
        return resp["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None


def get_contexts(resp):
    """Extract the list of retrieved chunks."""
    return resp.get("contexts", []) if isinstance(resp, dict) else []


if __name__ == "__main__":
    args = sys.argv[1:]
    route = "chat"
    if args and args[0] == "--context":
        route = "context"
        args = args[1:]

    if not args:
        print(__doc__)
        sys.exit(1)

    question = " ".join(args)
    resp = query(question, route=route)
    if resp is None:
        print("No response (all retries failed).", file=sys.stderr)
        sys.exit(1)

    if route == "chat":
        print("ANSWER:\n" + (get_answer_text(resp) or "<none>"))
    print("\nRETRIEVED CHUNKS:")
    for i, c in enumerate(get_contexts(resp), 1):
        src = c.get("source", "?")
        page = c.get("page", "?")
        score = c.get("score", "?")
        text = c.get("text", "").strip().replace("\n", " ")
        print(f"  [{i}] {src} p.{page} score={score}")
        print(f"      {text[:300]}{'...' if len(text) > 300 else ''}")
