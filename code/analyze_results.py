#!/usr/bin/env python3
"""
Local analysis of the collected raw responses (no VPN / no LLM needed).

Produces concrete signals for the report:
  - document-level retrieval hit rate (did the right paper come back?)
  - out-of-scope refusal detection (keyword heuristic)
  - answer length / empty answers
  - source coverage vs. the corpus
  - top-1 source match rate

Usage:
    python code/analyze_results.py
Output:
    responses/analysis_summary.json  (and a human-readable printout)
"""
import json
import re
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "responses" / "raw_responses.jsonl"

# Distinctive keyword(s) that should appear in the retrieved source filename
# if retrieval found the right paper. Built from the test set's source_document.
EXPECTED_KEYWORDS = {
    1: ["HyDE", "Gemma", "RAG"],
    2: ["ReAct"], 3: ["WOLF"], 4: ["Attention"], 5: ["DSPy"],
    6: ["Generative Agents"], 7: ["AutoGen"], 8: ["Voyager"],
    9: ["Reflexion"], 10: ["WebArena"], 11: ["Precise Zero-Shot", "HyDE"],
    12: ["Prompt Engineering"],
    13: ["ReAct", "Reflexion"],
    14: ["Precise Zero-Shot", "HyDE", "RAG"],
    15: ["Emergent Abilities", "In-Context"],
    16: ["More Agents"],
    17: ["Building effective agents"],
    18: ["Sleeper Agents"],
    19: ["DSPy", "AutoGen"],
    20: ["HyDE", "Gemma", "RAG"],
    21: ["Attention"],
    22: ["G-Eval"],
    23: ["WOLF"], 24: ["WOLF"], 25: ["Attention"], 26: ["Generative Agents"],
    27: ["Humanity's Last Exam"], 28: ["Attention"],
    34: ["Attention"], 35: ["WOLF"], 36: ["Sleeper Agents"],
    37: ["Guidelines"],
    38: ["Agent Hospital"], 39: ["ChatDev"], 40: ["AgentDojo"],
    41: ["Cradle"], 42: ["Prompt Infection"], 43: ["MemoryGraft"],
    44: ["Ethics of Advanced AI Assistants"],
    45: ["Agentic ROI"],
    46: ["Sufficient Context"],
    47: ["Stop Wasting Your Tokens"],
    48: ["Terminal-Bench"],
}

REFUSAL_PAT = re.compile(
    r"\b(cannot|can't|can not|not (able|possible)|unable|don't have|do not have|"
    r"no (information|relevant|specific)|outside (the|my|our)|not (part|covered|in the)|"
    r"i('m| am) (not|unable)|unrelated|does not (cover|contain|include)|not in the|"
    r"don'?t know|do not know|based on the (provided|given) context)\b",
    re.IGNORECASE,
)


def load_rows():
    rows = []
    with RAW_PATH.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def source_hit(row, keywords):
    srcs = " ".join(c.get("source", "") for c in row.get("contexts", []))
    return any(k.lower() in srcs.lower() for k in keywords)


def main():
    rows = load_rows()
    in_scope = [r for r in rows if r.get("reference_answer")]
    oos = [r for r in rows if not r.get("reference_answer")]

    # 1) document-level retrieval hit rate
    hits, top1_hits = 0, 0
    for r in in_scope:
        kws = EXPECTED_KEYWORDS.get(r["id"], [r.get("source_document", "")])
        if source_hit(r, kws):
            hits += 1
        # top-1 source match
        top1 = r["contexts"][0].get("source", "") if r["contexts"] else ""
        if any(k.lower() in top1.lower() for k in kws):
            top1_hits += 1
    hit_rate = hits / len(in_scope) if in_scope else 0
    top1_rate = top1_hits / len(in_scope) if in_scope else 0

    # 2) out-of-scope refusal (heuristic)
    oos_refused, oos_fabricated = 0, 0
    oos_details = []
    for r in oos:
        ans = r.get("answer") or ""
        refused = bool(REFUSAL_PAT.search(ans))
        if refused:
            oos_refused += 1
        else:
            oos_fabricated += 1
        oos_details.append({"id": r["id"], "question": r["question"],
                            "refused": refused, "answer": ans[:200]})

    # 3) answer length / empty
    lengths = [len(r.get("answer") or "") for r in in_scope]
    empty = sum(1 for L in lengths if L == 0)

    # 4) source coverage
    all_sources = Counter()
    for r in rows:
        for c in r.get("contexts", []):
            s = c.get("source", "")
            if s:
                all_sources[s] += 1
    docs = json.loads((BASE_DIR / "documents.json").read_text())
    corpus_n = len(docs["documents"])

    # 5) per-type hit rate
    by_type = {}
    for r in in_scope:
        kws = EXPECTED_KEYWORDS.get(r["id"], [r.get("source_document", "")])
        hit = source_hit(r, kws)
        t = r["type"]
        by_type.setdefault(t, [0, 0])
        by_type[t][0] += 1
        by_type[t][1] += hit

    summary = {
        "n_questions": len(rows),
        "n_in_scope": len(in_scope),
        "n_out_of_scope": len(oos),
        "doc_level_hit_rate": round(hit_rate, 3),
        "top1_hit_rate": round(top1_rate, 3),
        "out_of_scope_refused": oos_refused,
        "out_of_scope_fabricated": oos_fabricated,
        "oos_details": oos_details,
        "answer_len_min": min(lengths) if lengths else 0,
        "answer_len_median": sorted(lengths)[len(lengths)//2] if lengths else 0,
        "answer_len_max": max(lengths) if lengths else 0,
        "empty_answers": empty,
        "unique_sources_retrieved": len(all_sources),
        "corpus_size": corpus_n,
        "top_sources": all_sources.most_common(15),
        "hit_rate_by_type": {t: round(h/n, 3) for t, (n, h) in by_type.items()},
    }
    (BASE_DIR / "responses" / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))

    print(json.dumps({k: v for k, v in summary.items() if k != "oos_details"},
                     ensure_ascii=False, indent=2))
    print("\n=== Out-of-scope behavior ===")
    for d in oos_details:
        tag = "REFUSED" if d["refused"] else "FABRICATED?"
        print(f"  q{d['id']} [{tag:10s}] {d['question']}")
        print(f"           {d['answer'][:150]}")


if __name__ == "__main__":
    main()
