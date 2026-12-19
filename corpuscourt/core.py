"""CorpusCourt core: pack a whole corpus, audit it in ONE Savant request,
then mechanically verify every citation the model returns.

Why one request matters: a contradiction is a *pairwise, global* property.
Retrieval returns passages similar to a query; the other side of a
contradiction is often phrased completely differently, so top-k search
structurally misses it. Holding the entire corpus in a single 4M-token
SubQ Savant context is what makes exhaustive cross-document comparison
possible at all.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

SAVANT_MODEL = "subq-savant-1.4"
SAVANT_BASE = "https://api.subq.ai/v1"
CONTEXT_LIMIT = 4_000_000
TEXT_EXTS = {".txt", ".md", ".rst", ".csv", ".json", ".py", ".js", ".ts",
             ".html", ".xml", ".yaml", ".yml", ".toml", ".ini", ".log"}
ANCHOR_RE = re.compile(r"^\[(D\d{3,})[^\]]*\]\s?(.*)$")


def estimate_tokens(text: str) -> int:
    """Conservative estimate: ~4 chars/token for prose, never under-count
    dense numeric/code text by more than the safety margin we add."""
    return max(1, int(len(text) / 3.6))


@dataclass
class PackedDoc:
    doc_id: str
    path: str
    sha256: str
    lines: int
    chars: int


@dataclass
class Pack:
    text: str
    docs: list = field(default_factory=list)
    skipped_duplicates: list = field(default_factory=list)
    est_tokens: int = 0

    def manifest(self) -> dict:
        return {
            "documents": [vars(d) for d in self.docs],
            "skipped_exact_duplicates": self.skipped_duplicates,
            "estimated_tokens": self.est_tokens,
            "context_limit": CONTEXT_LIMIT,
            "fits_one_request": self.est_tokens < CONTEXT_LIMIT,
            "pack_sha256": hashlib.sha256(self.text.encode()).hexdigest(),
        }


def pack_corpus(root: str | Path, max_tokens: int = CONTEXT_LIMIT) -> Pack:
    """Pack every text file under root into one anchored document.

    Every line gets a stable anchor [D###:L####] so model findings can be
    verified mechanically against the exact source line afterwards.
    Exact-duplicate files are dropped (recorded in the manifest).
    Raises ValueError instead of silently truncating when over budget:
    a truncated corpus would invalidate the 'exhaustive' claim.
    """
    root = Path(root)
    ignore = {".git", ".hg", "node_modules", ".venv", "venv", "__pycache__",
              "vendor", "dist", "build", ".tox", ".mypy_cache"}
    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in TEXT_EXTS
        and not any(part in ignore or part.endswith("venv")
                    for part in p.relative_to(root).parts[:-1]))
    if not files:
        raise ValueError(f"no text documents found under {root}")
    seen_hashes: dict[str, str] = {}
    parts: list[str] = []
    docs: list[PackedDoc] = []
    dupes: list[str] = []
    for p in files:
        raw = p.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        rel = str(p.relative_to(root))
        if digest in seen_hashes:
            dupes.append(rel)
            continue
        seen_hashes[digest] = rel
        text = raw.decode("utf-8", errors="replace")
        doc_id = f"D{len(docs) + 1:03d}"
        lines = text.splitlines() or [""]
        parts.append(f"\n===== {doc_id} :: {rel} :: sha256:{digest[:12]} =====")
        for i, line in enumerate(lines, 1):
            parts.append(f"[{doc_id}:L{i:04d}] {line}")
        docs.append(PackedDoc(doc_id, rel, digest, len(lines), len(text)))
    packed = "\n".join(parts)
    est = estimate_tokens(packed)
    if est > max_tokens:
        raise ValueError(
            f"corpus is ~{est:,} tokens, over the {max_tokens:,}-token "
            "single-request budget; refusing to truncate silently")
    return Pack(packed, docs, dupes, est)


AUDIT_INSTRUCTIONS = """You are CorpusCourt, an exhaustive cross-document auditor.
The ENTIRE corpus follows in this single request. Do not sample. Compare
every document against every other document and report ONLY genuine
cross-document conflicts, in these categories:
- direct_contradiction: two passages that cannot both be true
- numeric_drift: same quantity/limit/price stated with different values
- definition_drift: same term defined incompatibly in different places
- superseded_but_cited: a newer rule replaces an older one, yet other
  documents still rely on the old rule
- missing_repeal: a document claims to replace/repeal something that does
  not exist anywhere in the corpus
- timeline_impossible: dates/deadlines that cannot all hold

Rules:
- Every finding needs BOTH sides, each with its exact anchor [D###:L####]
  and a verbatim quote copied character-for-character from that line.
- Sole exception, missing_repeal: side_b is {"anchor":"ABSENT",
  "quote":"<exact title claimed to be replaced>"} — the verifier checks
  that title truly appears nowhere else in the corpus.
- Never invent an anchor or quote. If unsure, omit the finding.
- Severity: critical (money/safety/legal exposure), major, minor.
- Explain in one sentence why both sides cannot stand, and which side a
  reader should trust (newer/more specific wins) or "unresolvable".

Reply with ONLY this JSON, no prose:
{"findings":[{"category":"...","severity":"critical|major|minor",
"side_a":{"anchor":"D001:L0001","quote":"verbatim"},
"side_b":{"anchor":"D002:L0001","quote":"verbatim"},
"why":"...","trust":"a|b|unresolvable"}],
"corpus_summary":"one sentence"}
"""


def build_prompt(pack: Pack) -> str:
    return (AUDIT_INSTRUCTIONS
            + f"\nCorpus: {len(pack.docs)} documents, "
              f"~{pack.est_tokens:,} tokens, one request.\n"
            + pack.text)


def call_savant(prompt: str, api_key: str | None = None,
                model: str = SAVANT_MODEL, timeout: int = 900) -> dict:
    """One OpenAI-compatible Chat Completions request to SubQ Savant.
    The whole corpus rides in this single call — that is the product."""
    key = api_key or os.environ.get("SUBQ_API_KEY")
    if not key:
        raise RuntimeError(
            "SUBQ_API_KEY not set. Get a free key at console.subq.ai "
            "(Savant is free through Dec 13, 2026).")
    body = json.dumps({
        "model": os.environ.get("SUBQ_MODEL", model),
        "temperature": 0.1,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    base = os.environ.get("SUBQ_BASE_URL", SAVANT_BASE).rstrip("/")
    req = urllib.request.Request(
        f"{base}/chat/completions", data=body,
        headers={"Authorization": f"Bearer {key}",
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Savant API HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Savant API unreachable: {exc}") from exc
    content = payload["choices"][0]["message"]["content"]
    return {"raw": content, "usage": payload.get("usage", {}),
            "findings_doc": parse_findings(content)}


def parse_findings(content: str) -> dict:
    """Tolerate code fences / surrounding prose around the JSON object."""
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("model reply contains no JSON object")
    doc = json.loads(content[start:end + 1])
    if not isinstance(doc.get("findings"), list):
        raise ValueError("model reply JSON has no findings list")
    return doc


def _line_index(pack_text: str) -> dict[str, str]:
    index: dict[str, str] = {}
    for line in pack_text.splitlines():
        m = re.match(r"^\[(D\d{3,}:L\d{4,})\]\s?(.*)$", line)
        if m:
            index[m.group(1)] = m.group(2)
    return index


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def verify_findings(pack_text: str, findings_doc: dict) -> dict:
    """Anti-hallucination gate: a finding survives only if both anchors
    exist in the packed corpus AND both quotes appear verbatim (modulo
    whitespace/case) on the cited lines. Rejected findings are reported,
    never silently dropped."""
    index = _line_index(pack_text)
    corpus_norm = _norm(pack_text)
    kept, rejected, seen_pairs = [], [], set()
    for f in findings_doc.get("findings", []):
        reasons = []
        anchors = [(f.get(s) or {}).get("anchor", "") for s in ("side_a", "side_b")]
        if anchors[0] and anchors[0] == anchors[1]:
            reasons.append("both sides cite the same line (not a cross-check)")
        pair = tuple(sorted(anchors))
        if pair in seen_pairs and all(anchors):
            reasons.append("duplicate of an earlier finding (same anchor pair)")
        seen_pairs.add(pair)
        for side in ("side_a", "side_b"):
            s = f.get(side) or {}
            anchor, quote = s.get("anchor", ""), s.get("quote", "")
            if anchor == "ABSENT":
                # Only legal for missing_repeal, and only if the claimed
                # title really is absent outside the citing line itself.
                if f.get("category") != "missing_repeal":
                    reasons.append(f"{side}: ABSENT only allowed for missing_repeal")
                elif len(_norm(quote)) < 4:
                    reasons.append(f"{side}: ABSENT claim quote too short")
                elif corpus_norm.count(_norm(quote)) > 1:
                    reasons.append(f"{side}: {quote!r} does exist in corpus")
                continue
            if anchor not in index:
                reasons.append(f"{side}: anchor {anchor!r} not in corpus")
            elif len(_norm(quote)) < 4:
                reasons.append(f"{side}: quote empty/too short to verify")
            elif _norm(quote) not in _norm(index[anchor]):
                reasons.append(f"{side}: quote not on line {anchor}")
        (rejected if reasons else kept).append(
            {**f, "rejection_reasons": reasons} if reasons else f)
    total = len(kept) + len(rejected)
    return {"verified": kept, "rejected": rejected,
            "citation_precision": (len(kept) / total) if total else 1.0}


def score_against_expected(verified: list, expected_doc: dict) -> dict:
    """Recall of verified findings vs planted ground truth.

    Each expected entry carries ``match`` terms (both conflicting values);
    it counts as found when one verified finding's two quotes together
    contain all terms (or, for missing_repeal, the claimed title). This
    turns the live Savant run into a single honest number for the README
    instead of a vibe.
    """
    hits, misses = [], []
    for exp in expected_doc.get("expected_findings", []):
        terms = [str(t).lower() for t in exp.get("match", [])]
        found = False
        for f in verified:
            quotes = " ".join(
                str((f.get(s) or {}).get("quote", "")).lower()
                for s in ("side_a", "side_b"))
            if terms and all(t in quotes for t in terms):
                found = True
                break
        (hits if found else misses).append(exp.get("topic", "?"))
    total = len(hits) + len(misses)
    return {"found": hits, "missed": misses,
            "recall": (len(hits) / total) if total else 0.0,
            "found_count": len(hits), "expected_count": total}
