"""CorpusCourt CLI: pack | audit | report | bench"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

from .core import (build_prompt, call_savant, pack_corpus,
                   score_against_expected, verify_findings)

SEV_COLOR = {"critical": "#ff3b30", "major": "#ff9500", "minor": "#ffd60a"}
SEV_ORDER = {"critical": 0, "major": 1, "minor": 2}


def render_report(manifest: dict, verified: list, rejected: list,
                  summary: str = "") -> str:
    verified = sorted(verified,
                        key=lambda f: SEV_ORDER.get(f.get("severity"), 3))
    rows = []
    for f in verified:
        c = SEV_COLOR.get(f.get("severity", "minor"), "#999")
        rows.append(
            f'<article><span class="sev" style="background:{c}">'
            f'{html.escape(f.get("severity","?"))}</span> '
            f'<b>{html.escape(f.get("category",""))}</b>'
            f'<div class="side">A · {html.escape(f["side_a"]["anchor"])}'
            f'<blockquote>{html.escape(f["side_a"]["quote"])}</blockquote></div>'
            f'<div class="side">B · {html.escape(f["side_b"]["anchor"])}'
            f'<blockquote>{html.escape(f["side_b"]["quote"])}</blockquote></div>'
            f'<p>{html.escape(f.get("why",""))} '
            f'<i>Trust: {html.escape(str(f.get("trust","")))}</i></p></article>')
    return f"""<!doctype html><meta charset=utf-8>
<title>CorpusCourt report</title>
<style>body{{font-family:system-ui;background:#0a0f0a;color:#e8f5e9;max-width:900px;margin:2rem auto;padding:0 1rem}}
h1 span{{color:#b6ff2e}}article{{background:#121a12;border:1px solid #2a3a2a;border-radius:12px;padding:1rem;margin:1rem 0}}
.sev{{color:#000;font-weight:700;border-radius:6px;padding:.1rem .5rem;text-transform:uppercase;font-size:.75rem}}
blockquote{{border-left:3px solid #b6ff2e;margin:.4rem 0;padding-left:.8rem;color:#cfe8cf}}
.side{{margin-top:.6rem;font-family:monospace;font-size:.85rem}}</style>
<h1>Corpus<span>Court</span></h1>
<p>{len(manifest['documents'])} documents · ~{manifest['estimated_tokens']:,} tokens ·
<b>one</b> SubQ Savant request · {len(verified)} verified findings ·
{len(rejected)} rejected by citation check</p>
{('<p><i>' + html.escape(summary) + '</i></p>') if summary else ''}
{''.join(rows) or '<p>No verified contradictions found.</p>'}
{('<details><summary>' + str(len(rejected)) + ' rejected by citation verifier</summary><ul>'
  + ''.join('<li>' + html.escape('; '.join(r.get('rejection_reasons', []))) + '</li>'
            for r in rejected) + '</ul></details>') if rejected else ''}"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="corpuscourt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pack", "audit"):
        p = sub.add_parser(name)
        p.add_argument("corpus")
        p.add_argument("--out", default="corpuscourt-out")
    sub.add_parser("bench")
    sc = sub.add_parser("score", help="recall of verified findings vs ground truth")
    sc.add_argument("findings_verified_json")
    sc.add_argument("expected_json")
    args = ap.parse_args(argv)

    if args.cmd == "score":
        verified = json.loads(Path(args.findings_verified_json).read_text())
        expected = json.loads(Path(args.expected_json).read_text())
        print(json.dumps(score_against_expected(
            verified.get("verified", verified), expected), indent=2))
        return 0

    if args.cmd == "bench":
        from .bench import run_bench
        print(json.dumps(run_bench(), indent=2))
        return 0

    pack = pack_corpus(args.corpus)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(pack.manifest(), indent=2))
    (out / "packed_corpus.txt").write_text(pack.text)
    print(f"packed {len(pack.docs)} docs, ~{pack.est_tokens:,} tokens, "
          f"{len(pack.skipped_duplicates)} exact dupes dropped -> {out}/")
    if args.cmd == "pack":
        (out / "prompt.txt").write_text(build_prompt(pack))
        print("prompt.txt written (send as ONE Savant request)")
        return 0

    result = call_savant(build_prompt(pack))
    check = verify_findings(pack.text, result["findings_doc"])
    (out / "findings_raw.json").write_text(json.dumps(result, indent=2))
    (out / "findings_verified.json").write_text(json.dumps(check, indent=2))
    (out / "report.html").write_text(render_report(
        pack.manifest(), check["verified"], check["rejected"],
        summary=result["findings_doc"].get("corpus_summary", "")))
    print(f"usage={result['usage']} verified={len(check['verified'])} "
          f"rejected={len(check['rejected'])} "
          f"citation_precision={check['citation_precision']:.2f}")
    print(f"report: {out}/report.html")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
