"""Pipeline orchestration and command-line entry point."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from .extraction import Extraction, extract
from .llm import GeminiClient, LLMError, QuotaExhausted
from .loader import Claim, Document, load_claims, load_document, load_policy, parse_total
from .rules import MANUAL_REVIEW, Result, evaluate

log = logging.getLogger("expense_pipeline")
ROOT = Path(__file__).resolve().parent.parent


def find_duplicates(claims: list[Claim], docs: dict[str, Document],
                    extractions: dict[str, Extraction] | None = None) -> dict[str, list[str]]:
    """Map claim id -> ids of other claims that use the same document.

    Same document = same file, same normalised text, or (when the AI extraction is
    available) the same vendor + document number.
    """
    groups: dict[str, set[str]] = defaultdict(set)
    for c in claims:
        doc = docs.get(c.document)
        groups[f"file:{c.document}"].add(c.id)
        if doc:
            groups[f"sha:{doc.file_sha256}"].add(c.id)
            if doc.text:
                groups[f"text:{doc.content_fingerprint}"].add(c.id)
        ex = (extractions or {}).get(c.id)
        if ex and ex.document_number.strip() and ex.vendor.strip():
            key = re.sub(r"\W+", "", (ex.vendor + "|" + ex.document_number).lower())
            groups[f"num:{key}"].add(c.id)

    dupes: dict[str, set[str]] = defaultdict(set)
    for ids in groups.values():
        if len(ids) > 1:
            for i in ids:
                dupes[i] |= ids - {i}
    return {k: sorted(v, key=int) for k, v in dupes.items()}


def failure_result(claim: Claim, reason: str) -> Result:
    return Result(
        id=claim.id,
        category="other",
        amount_eur=round(claim.amount_eur, 2),
        decision=MANUAL_REVIEW,
        reasoning=(f"Automatic processing failed ({reason}). Reviewer should check: "
                   f"the document {claim.document} manually against the expense policy."),
    )


def write_results(path: Path, results: list[Result]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "category", "amount_eur", "decision", "reasoning"])
        for r in results:
            writer.writerow([r.id, r.category, f"{r.amount_eur:.2f}", r.decision, r.reasoning])


def run(args: argparse.Namespace) -> int:
    load_dotenv(ROOT / ".env")
    claims = load_claims(args.claims)
    if args.limit:
        claims = claims[: args.limit]
    policy = load_policy(args.policy)

    docs: dict[str, Document] = {}
    for c in claims:
        path = args.documents / c.document
        if c.document not in docs and path.exists():
            docs[c.document] = load_document(path)

    client = GeminiClient(
        api_key=os.getenv("GEMINI_API_KEY", ""),
        model=args.model or os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest"),
        rpm=int(os.getenv("GEMINI_RPM", "12")),
        cache_dir=None if args.no_cache else ROOT / ".cache" / "llm",
    )
    log.info("Processing %d claims with %s (max %d requests/min)", len(claims), client.model, client.limiter.rpm)

    extractions: dict[str, Extraction] = {}
    failures: dict[str, str] = {}
    quota_error: str | None = None
    for n, c in enumerate(claims, 1):
        doc = docs.get(c.document)
        if quota_error:
            failures[c.id] = quota_error
            continue
        if doc is None:
            failures[c.id] = f"document {c.document} not found"
            continue
        try:
            extractions[c.id] = extract(client, c, doc, policy)
            log.info("[%d/%d] claim %s: extracted %s", n, len(claims), c.id, c.document)
        except QuotaExhausted as exc:
            log.error("[%d/%d] claim %s: %s; skipping the remaining claims", n, len(claims), c.id, exc)
            quota_error = failures[c.id] = f"AI model unavailable: {exc}"
        except LLMError as exc:
            log.error("[%d/%d] claim %s: AI step failed: %s", n, len(claims), c.id, exc)
            failures[c.id] = f"AI model unavailable: {exc}"
        except Exception as exc:  # never let one bad document stop the batch
            log.exception("[%d/%d] claim %s: unexpected error", n, len(claims), c.id)
            failures[c.id] = f"unexpected error: {exc.__class__.__name__}"

    duplicates = find_duplicates(claims, docs, extractions)
    results: list[Result] = []
    for c in claims:
        if c.id in failures:
            results.append(failure_result(c, failures[c.id]))
        else:
            doc = docs[c.document]
            results.append(evaluate(c, extractions[c.id], duplicates.get(c.id), parse_total(doc.text)))

    write_results(args.output, results)
    if args.details:
        details = [
            {"claim": asdict(c), "extraction": asdict(extractions[c.id]) if c.id in extractions else None,
             "result": asdict(r)}
            for c, r in zip(claims, results)
        ]
        args.details.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")

    counts: dict[str, int] = defaultdict(int)
    for r in results:
        counts[r.decision] += 1
    log.info("Wrote %s: %s", args.output, dict(counts))
    compared = [(r, extractions[r.id]) for r in results if r.id in extractions and extractions[r.id].recommended_decision]
    if compared:
        agree = sum(r.decision == ex.recommended_decision for r, ex in compared)
        log.info("AI reviewer agreed with the final decision on %d/%d claims", agree, len(compared))
        for r, ex in compared:
            if r.decision != ex.recommended_decision:
                log.info("  claim %s: final %s, AI recommended %s (%s)", r.id, r.decision,
                         ex.recommended_decision, ex.recommendation_reason)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AI pipeline for expense claim processing")
    p.add_argument("--claims", type=Path, default=ROOT / "data" / "claims.csv")
    p.add_argument("--documents", type=Path, default=ROOT / "data" / "documents")
    p.add_argument("--policy", type=Path, default=ROOT / "policy" / "expense_policy.md")
    p.add_argument("--output", type=Path, default=ROOT / "results.csv")
    p.add_argument("--details", type=Path, default=ROOT / "results_details.json",
                   help="JSON with AI extractions and rule findings per claim (audit trail)")
    p.add_argument("--model", help="override GEMINI_MODEL")
    p.add_argument("--limit", type=int, help="process only the first N claims")
    p.add_argument("--no-cache", action="store_true", help="ignore cached model responses")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    try:
        return run(args)
    except LLMError as exc:  # e.g. missing API key
        log.error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
