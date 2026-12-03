#!/usr/bin/env python3
"""
System tests for the LiteratureExplorer endpoint (beyond Ragas scores).

Subcommands (run with the endpoint reachable from anywhere):
    python code/system_tests.py latency     # time N chat requests (no cache)
    python code/system_tests.py errors      # error handling (bad key, bad JSON, ...)
    python code/system_tests.py consistency # same question 3x, compare answers
    python code/system_tests.py coverage    # which source docs are actually retrieved

Usage note: latency/errors/consistency make a small number of live requests.
coverage only reads responses/raw_responses.jsonl (no network).
"""
import json
import sys
import time
import statistics
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from query_endpoint import load_env, BASE_DIR, _post, _load_cache

ENV = load_env()
BASE_URL = ENV.get("ENDPOINT_BASE_URL")
API_KEY = ENV.get("ENDPOINT_API_KEY")
RAW_PATH = BASE_DIR / "responses" / "raw_responses.jsonl"


def latency(n=10):
    print(f"Measuring latency over {n} fresh chat requests (no cache)...")
    times = []
    q = "What is WOLF?"
    for i in range(n):
        t0 = time.time()
        try:
            _post("/v1/chat/completions",
                  {"messages": [{"role": "user", "content": q}]})
            dt = time.time() - t0
        except Exception as e:
            dt = None
            print(f"  request {i} failed: {e}")
        if dt is not None:
            times.append(dt)
            print(f"  {i+1}: {dt:.2f}s")
        time.sleep(0.5)
    if times:
        times.sort()
        print(f"\nmedian={statistics.median(times):.2f}s  "
              f"p95={times[int(len(times)*0.95)-1]:.2f}s  "
              f"min={times[0]:.2f}s  max={times[-1]:.2f}s  n={len(times)}")


def errors():
    print("Error handling tests...")
    tests = [
        ("bad api key", "POST", "/v1/chat/completions",
         {"messages": [{"role": "user", "content": "hi"}]}, "wrong-key"),
        ("malformed JSON body", "POST", "/v1/chat/completions", None, None),
        ("unknown route", "GET", "/v1/nonexistent", None, None),
        ("missing messages field", "POST", "/v1/chat/completions", {}, None),
        ("empty query (context)", "POST", "/v1/context", {"query": ""}, None),
    ]
    for name, method, path, body, key in tests:
        url = BASE_URL.rstrip("/") + path
        import urllib.request, urllib.error
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        else:
            headers["Authorization"] = f"Bearer {API_KEY}"
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                status, bodytext = r.status, r.read()[:200].decode(errors="replace")
        except urllib.error.HTTPError as e:
            status, bodytext = e.code, e.read()[:200].decode(errors="replace")
        except Exception as e:
            status, bodytext = "ERR", str(e)
        print(f"  [{status:>3}] {name:28s} -> {bodytext.replace(chr(10),' ')[:120]}")
        time.sleep(0.5)


def consistency(question="What is WOLF?", n=3):
    print(f"Consistency: asking the same question {n} times...")
    answers = []
    from query_endpoint import query, get_answer_text
    for i in range(n):
        resp = query(question, route="chat", use_cache=False)
        a = get_answer_text(resp) or ""
        answers.append(a)
        print(f"  run {i+1}: {a[:80]}...")
        time.sleep(0.5)
    all_same = len(set(answers)) == 1
    print(f"\nAll {n} answers identical: {all_same}")


def coverage():
    print("Coverage: which source documents were actually retrieved?")
    docs = json.loads((BASE_DIR / "documents.json").read_text())
    corpus_titles = {d["title"] for d in docs["documents"]}

    rows = []
    with RAW_PATH.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    seen_sources = set()
    for r in rows:
        for c in r.get("contexts", []):
            src = c.get("source", "")
            if src:
                seen_sources.add(src)

    print(f"  unique source files retrieved: {len(seen_sources)}")
    print(f"  documents in corpus (sheet):   {len(corpus_titles)}")
    print("\n  Retrieved sources (sample):")
    for s in sorted(seen_sources):
        print(f"    {s}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "latency"
    {"latency": latency, "errors": errors,
     "consistency": consistency, "coverage": coverage}[cmd]()
