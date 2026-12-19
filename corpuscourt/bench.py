"""Local benchmark (no API key needed): proves the parts that are ours —
pack completeness at scale, citation-verifier precision, and why a
keyword/retrieval baseline structurally misses paraphrased contradictions.
The Savant-side recall number can only be measured with a live API key;
this bench deliberately does not fabricate it."""
from __future__ import annotations

import random
import tempfile
import time
from pathlib import Path

from .core import pack_corpus, verify_findings

TOPICS = [("refund window", "30 days", "14 days"),
          ("support response time", "4 hours", "48 hours"),
          ("password minimum length", "12 characters", "6 characters"),
          ("data retention period", "7 years", "90 days"),
          ("free shipping threshold", "$50", "$200"),
          ("warranty length", "24 months", "6 months"),
          ("session timeout", "15 minutes", "8 hours"),
          ("backup frequency", "every hour", "once a week"),
          ("rate limit", "1000 requests per minute", "60 requests per minute"),
          ("trial length", "30 days", "7 days")]
# Paraphrases share almost no keywords with the canonical statement —
# exactly the pairs top-k retrieval fails to co-retrieve.
PARAPHRASE = ["customers may send items back within {v} of delivery",
              "our team replies to tickets inside {v}",
              "credentials must contain at least {v}",
              "records are purged after {v} in the archive",
              "orders above {v} ship at no charge",
              "coverage against defects lasts {v}",
              "idle logins expire after {v}",
              "snapshots of the database run {v}",
              "clients may call the API at most {v}",
              "new accounts evaluate the product for {v}"]


def build_synthetic(n_docs: int = 200, seed: int = 7) -> tuple[Path, list]:
    rng = random.Random(seed)
    root = Path(tempfile.mkdtemp(prefix="corpuscourt-bench-"))
    planted = []
    filler = ("This section describes routine operational procedure and "
              "contains no policy values. " * 12)
    for i in range(n_docs):
        (root / f"doc_{i:03d}.md").write_text(
            f"# Operations handbook part {i}\n{filler}\n")
    for j, (topic, va, vb) in enumerate(TOPICS):
        a, b = rng.randrange(n_docs), rng.randrange(n_docs)
        while b == a:
            b = rng.randrange(n_docs)
        pa, pb = root / f"doc_{a:03d}.md", root / f"doc_{b:03d}.md"
        pa.write_text(pa.read_text() + f"\nThe {topic} is {va}.\n")
        pb.write_text(pb.read_text() + "\n" + PARAPHRASE[j].format(v=vb) + ".\n")
        planted.append({"topic": topic, "doc_a": pa.name, "doc_b": pb.name,
                        "value_a": va, "value_b": vb})
    return root, planted


def keyword_baseline(root: Path, planted: list) -> float:
    """Simulate retrieval: for each planted pair, would searching the
    canonical topic phrase co-retrieve the paraphrased other side?"""
    hits = 0
    for p in planted:
        other = (root / p["doc_b"]).read_text().lower()
        if all(w in other for w in p["topic"].split()):
            hits += 1
    return hits / len(planted)


def run_bench(n_docs: int = 200) -> dict:
    root, planted = build_synthetic(n_docs)
    t0 = time.time()
    pack = pack_corpus(root)
    pack_seconds = time.time() - t0
    # Pack completeness: every planted statement present with an anchor.
    present = sum(1 for p in planted
                  if p["value_a"] in pack.text and p["value_b"] in pack.text)
    # Verifier precision: feed 10 true-citation + 10 hallucinated findings.
    lines = [l for l in pack.text.splitlines() if l.startswith("[D")]
    import re
    findings = []
    for i in range(10):
        a = re.match(r"^\[(D\d+:L\d+)\]\s?(.*)$", lines[i])
        b = re.match(r"^\[(D\d+:L\d+)\]\s?(.*)$", lines[i + 10])
        findings.append({"category": "x", "severity": "minor",
                         "side_a": {"anchor": a.group(1),
                                    "quote": a.group(2)[:40]},
                         "side_b": {"anchor": b.group(1),
                                    "quote": b.group(2)[:40]},
                         "why": "t", "trust": "a"})
    for i in range(10):
        findings.append({"category": "x", "severity": "minor",
                         "side_a": {"anchor": f"D999:L{i:04d}", "quote": "fake"},
                         "side_b": {"anchor": "D001:L0001", "quote": "not here"},
                         "why": "t", "trust": "a"})
    check = verify_findings(pack.text, {"findings": findings})
    return {
        "documents": len(pack.docs),
        "estimated_tokens": pack.est_tokens,
        "fits_one_savant_request": pack.est_tokens < 4_000_000,
        "pack_seconds": round(pack_seconds, 3),
        "planted_contradictions": len(planted),
        "planted_pairs_fully_present_in_pack": present,
        "pack_pair_coverage": present / len(planted),
        "keyword_retrieval_corecall": keyword_baseline(root, planted),
        "verifier_kept_true": len(check["verified"]),
        "verifier_rejected_hallucinated": len(check["rejected"]),
        "note": "Savant recall NOT measured locally (needs API key); "
                "pack coverage + verifier are the locally provable parts.",
    }
