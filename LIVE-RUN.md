# Live Savant run — 19 Dec 2026

- Surface: console.subq.ai Playground, model `subq-savant-1.4`, one request
  containing the entire packed demo corpus (8 documents, line anchors).
- Free period: console banner "FREE — Savant and Snap are free to use right
  now. Your requests won't use any credits." Balance before/after: $0.00.
- Metrics shown by the console: first word 67.7 s, total 73.0 s,
  tokens in 1,081, tokens out 7,867.
- Savant returned 8 findings as JSON (`live-out/findings_savant_raw.json`).
- Mechanical citation verification (`corpuscourt.core.verify_findings`):
  8 verified, 0 rejected (`live-out/findings_verified.json`).
- Score vs planted ground truth (`demo_corpus_expected.json`):
  found 8/8, missed none, recall 1.0.
- Human-readable report: `live-out/report.html`.
- Local tests: 12/12 PASS (`python3 -m unittest discover -s tests`).
