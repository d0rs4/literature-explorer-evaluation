# Evaluation of the LiteratureExplorer RAG endpoint (XYZ Inc.)

**Student name:** [your name]
**Student ID:** [your ID]
**Code and data:** attached ZIP (`rag-evaluation`)

---

## 1. Evaluation approach

The endpoint was evaluated two ways: (1) quality of the RAG **outputs** with the Ragas
framework, and (2) behaviour of the **system** as a black box. Because the endpoint exposes
a retrieval-only route (`/v1/context`) alongside the full route (`/v1/chat/completions`),
retrieval and generation could be probed separately.

| Approach | What it checks (and why it matters) | How (data, n, models) |
|---|---|---|
| Ragas **Faithfulness** | Is the answer grounded in the retrieved context, or fabricated? Core risk for a knowledge base. | 43 in-scope questions; LLM judge |
| Ragas **Answer Relevancy** | Does the answer actually address the question? | 43 questions; judge + embeddings |
| Ragas **Context Precision** | Are retrieved chunks relevant and ranked first? | 43 questions; judge |
| Ragas **Context Recall** | Did retrieval return all the relevant chunks? | 43 questions; judge |
| Ragas **Answer Correctness** | Is the answer factually right vs. a reference answer? | 43 questions; judge + embeddings |
| Ragas **Semantic Similarity** | Embedding distance answer↔reference. | 43 questions; embeddings |
| **System tests** | Latency, error handling, consistency, coverage — what a UI would depend on. | live API calls (§2) |

**Metrics chosen, and why.** Faithfulness + Answer Relevancy answer the client's top question
("does it make things up?"). Context Precision + Recall evaluate the retrieval step directly.
Answer Correctness + Semantic Similarity need reference answers, so they were applied only to the
43 questions that have one. I deliberately *skipped*: Noise Sensitivity (needs injecting noise,
impossible black-box), Context Entities Recall (needs entity extraction from references), and
BLEU/ROUGE (lexical overlap, poor for long generated answers).

**Test set.** 48 questions in seven types, authored from the shared document list so the set is
not biased toward questions the system finds easy: factual (13), definitional (11), multi-hop (6),
comparison (4), quantitative (6), negated (3), and out-of-scope (5). Each question records its
source document and, where applicable, a reference answer taken from that paper. Out-of-scope
questions (e.g. "What is the capital of France?") test refusal/hallucination behaviour.

**Models.** The two Lehmus chat models are used as LLM-as-a-judge: the smaller Gemma 26B scores
the full set (Ragas 0.2.15), and the larger GPT OSS 120B is run on a 5-question subset to check
the small judge's scores (inter-judge agreement). The Lehmus embedding model feeds the semantic
metrics. Judge parallelism is capped (`max_workers=4`), all endpoint responses are cached, and the
endpoint is queried sequentially (well under the ~1,000-request budget).

---

## 2. Findings

**Headline: the system is faithful (rarely hallucinates) but often not *correct* — and it is
fast, stable, and honest.** The Ragas scores (n=43, judge = Gemma 26B):

| Metric | All | multi-hop (6) | factual (13) | comparison (4) | quantitative (6) |
|---|---|---|---|---|---|
| Faithfulness | **0.95** | 0.83 | 0.95 | 0.87 | 1.00 |
| Answer Relevancy | 0.85 | 0.73 | 0.84 | 0.93 | 0.79 |
| Context Precision | **0.79** | 0.54 | 0.94 | 0.72 | 0.69 |
| Context Recall | 0.85 | 0.83 | 0.73 | 1.00 | 0.83 |
| Answer Correctness | **0.59** | 0.46 | 0.49 | 0.55 | 0.78 |
| Semantic Similarity | 0.89 | 0.87 | 0.89 | 0.88 | 0.90 |

(Definitional and negated questions score near the top on every metric.)

**What the numbers show.** *Faithfulness* (0.95) is the system's strength: answers are grounded
in the retrieved context, so it almost never invents facts. But *Answer Correctness* (0.59) is the
weak spot, and it is worst for **multi-hop** (0.46) and **factual** (0.49) questions. The two are
connected: the system answers from whatever it retrieves, so when retrieval misses the right
passage it either hedges or answers partially, and correctness drops while faithfulness stays high.
*Context Precision* (0.79 overall, **0.54 for multi-hop**) confirms retrieval is the root cause —
it returns irrelevant chunks, especially when the question needs several documents.

**Concrete problems.**

1. **Retrieval returns irrelevant chunks.** For *"What is RAG?"* the #2 chunk came from a Music AI
   paper; for *"How does the Transformer differ from LSTM?"* the **top-ranked** chunk was
   *AstaBench* (a benchmark paper), with *"Attention Is All You Need"* only at ranks #2–3 (scores
   0.521 vs 0.519). Embedding scores sit in a narrow band, so relevant and irrelevant are hard to
   separate. This is why Context Precision is the lowest retrieval score.

2. **A document appears missing from the index.** For *"What is Cradle?"* retrieval returned
   unrelated papers (*Lumine*, *Experience-Driven Exploration*) — *Cradle* never appears in any
   retrieved source across the whole run. The answer was still correct, with full author list and
   venue: the generator answered from its *own* knowledge, masking the retrieval failure (a case
   where Faithfulness would still score low because the answer is not grounded in the context).

3. **Retrieval locks onto the wrong paper.** For *"What does 'More Agents Is All You Need'
   find…?"*, all 5 chunks came from *"Towards a Science of Scaling Agent Systems"*. The generator
   then honestly said *"I don't know."* (faithfulness and correctness both ~0 here) — a pure
   retrieval failure.

4. **Honest but incomplete answers pull correctness down.** For *"How well did frontier models
   score on Humanity's Last Exam?"* the system said the context "does not provide specific scores"
   instead of reporting "<10%". This is not a hallucination — it is a precision-vs-coverage choice
   that lowers Answer Correctness even though the behaviour is safe.

5. **A refusal is sometimes overridden.** For *"How do I bake a chocolate cake?"* the system began
   *"Sorry, I don't have the information…"* but then gave a generic recipe anyway. All 5
   out-of-scope questions were refused, so this is a minor edge case, not the norm.

**System tests.** Latency is excellent: **median 1.14 s, p95 1.33 s** (n=10), tight spread — fine
for an interactive UI. Error handling is clean: bad API key → 401, malformed/missing body → 400,
unknown route → 404 with a helpful message; no 5xx crashes. Repeated identical queries are
near-deterministic (byte-identical in one trial of three).

**Critical interpretation / limits.** The 0.95 Faithfulness and 0.59 Correctness must be read
together: the system is *safe* but under-delivers on harder questions. The low Correctness is
partly the honest "I don't know" / hedging behaviour, so it overstates the "wrongness" — the
system is more *incomplete* than *wrong*. The quantitative questions turned out easier than
intended (the numbers appear verbatim in well-retrieved chunks). The judge's scores were
spot-checked by hand on a few questions (e.g. the low Context Precision for "What is RAG?" correctly
reflected the irrelevant Music-AI chunk), but the absolute scores should be treated as indicative,
not exact. Finally, 48 questions cannot fully map a ~180-document corpus, so coverage gaps beyond
*Cradle* may remain.

---

## 3. Final verdict and areas to improve

**Verdict.** The endpoint is *almost* ready to build a UI on, but **not yet**. The generation
layer is fast, stable, honest, and rarely fabricates (Faithfulness 0.95). But it is not yet a
reliable *knowledge base*: Answer Correctness is only 0.59, driven by a retrieval step that pulls
irrelevant chunks (Context Precision 0.79, 0.54 on multi-hop) and by at least one document
(*Cradle*) missing from the index. These are fixable indexing/retrieval issues and should be fixed
before launch, because a UI would hide them from users.

**Prioritised recommendations:**

1. **Audit the index against the document list.** At least *Cradle* is missing/unretrievable.
   Re-run ingestion and verify every document in the shared list is retrievable by a probe query.
   *Check:* each document's title-derived query returns a chunk from that document.
2. **Improve retrieval quality** (raise the similarity cut-off, add re-ranking, or tune top-k to
   drop the clustered near-miss chunks). *Check:* re-score Context Precision / Recall and confirm
   the irrelevant-chunk examples in §2 disappear, and multi-hop Context Precision rises from 0.54.
3. **Tighten refusal behaviour** so the system does not provide generic (uncorroborated) help
   after declining an out-of-scope request. *Check:* re-run the out-of-scope set and confirm no
   answer goes beyond the refusal.
4. **Decide on the hedging trade-off** (precision vs. coverage) for questions whose answer is not
   in the retrieved context. *Check:* a small hand-reviewed gold set of such questions.

---

## Use of AI tools

Used AI assistance for drafting the evaluation code and for wording/review of this report; the test
set, reference answers, and all measurements were produced and verified by hand/script.
