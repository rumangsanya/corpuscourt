# CorpusCourt ⚖️

**RAG finds passages similar to your query. CorpusCourt finds where your
entire archive disagrees with itself — in one 4M-token SubQ Savant request.**

Point it at a folder of policies, contracts, docs, or a whole repo's
documentation. CorpusCourt packs *every* document into a single request to
**SubQ Savant (`subq-savant-1.4`, 4M-token context)** and asks it to compare
every document against every other: direct contradictions, numeric drift
(refund window: 30 days here, two weeks there), definition drift,
superseded-but-still-cited rules, missing repeals, impossible timelines.

## Why this needs long context (and why RAG can't do it)

A contradiction is a **pairwise, global** property. Retrieval returns
passages *similar to a query* — but the other side of a contradiction is
usually phrased completely differently ("refund within 30 days" vs "send it
back within two weeks"), so top-k search structurally never co-retrieves
both sides. In our local benchmark, keyword co-retrieval of planted
paraphrased contradictions scored **0.0**, while the whole-corpus pack
covered **10/10 pairs**. Exhaustive comparison is only possible when the
model can hold the entire corpus at once. That is exactly Savant.

## How Savant is used

1. **Pack** — every text file is packed with stable line anchors
   `[D003:L0042]`, SHA-256 manifest, exact-duplicate removal, and a hard
   token-budget guard (refuses to truncate silently — a truncated corpus
   would void the "exhaustive" claim).
2. **Audit** — the *entire* packed corpus is sent in **one** OpenAI-compatible
   request to `https://api.subq.ai/v1/chat/completions`
   (model `subq-savant-1.4`). No chunking, no embeddings, no retrieval.
3. **Verify** — every finding must cite both sides with anchor + verbatim
   quote. A mechanical citation checker re-reads the packed corpus and
   **rejects any finding whose anchor or quote doesn't exist** (empty
   quotes, same-line self-citations, and duplicates are rejected too;
   `missing_repeal` findings must prove the repealed title is truly
   absent) — hallucinated findings never reach the report.
4. **Report** — a self-contained HTML report, severity-ranked, with both
   conflicting passages side by side.

## Quickstart

```bash
export SUBQ_API_KEY=...        # free key: console.subq.ai
python3 -m corpuscourt audit demo_corpus --out demo-out
open demo-out/report.html

python3 -m corpuscourt pack  demo_corpus   # pack + prompt, no API call
python3 -m corpuscourt bench               # local benchmark, no key
python3 -m corpuscourt score demo-out/findings_verified.json demo_corpus_expected.json
python3 -m unittest discover -s tests      # 12 tests
```

Zero dependencies — Python 3.10+ standard library only.

## Demo corpus

`demo_corpus/` is a fictional company's 8 documents with 8 planted
contradictions (ground truth in `demo_corpus_expected.json`): refund window
30 days vs two weeks, data retention 7 years vs 90 days, password minimum
12 vs 6 characters, free-shipping $50 vs $200, warranty 24 vs 6 months,
support response 4h vs 48h, session timeout 15 min vs 8 hours, and a repeal
of a charter that doesn't exist.

## Local benchmark (measured, reproducible)

```
200 docs, ~62,625 tokens, pack 0.079s, fits one Savant request
planted paraphrased contradictions: 10
whole-corpus pack pair coverage:    1.0   (10/10)
keyword-retrieval co-recall:        0.0   (0/10)
citation verifier: 10/10 true kept, 10/10 hallucinated rejected
scale check: 2,000 docs ≈ 624,521 tokens packed in 0.46s
```

Savant-side recall is measured by running `audit` with a live key, then
`score` against `demo_corpus_expected.json` — we don't claim a number we
haven't run. (The bundled sample findings score 5/8 by construction;
they are a UI preview, not a Savant run.)

## Categories judged

Best Document Intelligence (primary) · Grand Prize · Most Viral.
Built for the Subquadratic Contextmaxxing Competition.

## Live Savant run (19 Dec 2026)

Run for real on **SubQ Savant (`subq-savant-1.4`)** via console.subq.ai
Playground while Savant was free ("requests won't use any credits";
balance stayed $0.00). One request, whole demo corpus packed with anchors:
**1,081 tokens in, 7,867 tokens out, 73.0 s total.**

Result: **8 findings, 8/8 citation-verified, 0 rejected, recall 8/8 (1.0)**
against the planted ground truth (`demo_corpus_expected.json`) — refund
window, password minimum, session timeout, data retention, free-shipping
threshold, warranty length, support first response, and the missing repeal.
Raw Savant JSON, verified findings, manifest and HTML report are in
[`live-out/`](live-out/); details in [`LIVE-RUN.md`](LIVE-RUN.md).
