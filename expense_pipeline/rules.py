"""Deterministic policy engine.

Takes the claim, the AI extraction and cross-claim facts (duplicates) and applies
the expense policy. Every decision is explained by the list of findings that
produced it, so a reviewer can see exactly which rule fired.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .extraction import CATEGORIES, Extraction
from .loader import Claim

APPROVED, REJECTED, MANUAL_REVIEW = "APPROVED", "REJECTED", "MANUAL_REVIEW"

MEAL_LIMIT = 30.0
CLIENT_MEAL_LIMIT = 80.0
ACCOMMODATION_PER_NIGHT_LIMIT = 120.0
PURCHASE_REVIEW_THRESHOLD = 200.0  # equipment / software / services: > 200 -> manual review
AMOUNT_TOLERANCE = 0.01


@dataclass
class Finding:
    severity: str  # REJECTED or MANUAL_REVIEW
    message: str
    check: str = ""  # what the human reviewer should verify (MANUAL_REVIEW only)
    blocking: bool = False  # forces MANUAL_REVIEW regardless of other findings


@dataclass
class Result:
    id: str
    category: str
    amount_eur: float
    decision: str
    reasoning: str
    findings: list[Finding] = field(default_factory=list)


def category_totals(ex: Extraction) -> dict[str, float]:
    totals: dict[str, float] = {}
    for item in ex.line_items:
        totals[item.category] = totals.get(item.category, 0.0) + item.amount
    return totals


def primary_category(ex: Extraction) -> str:
    """Category with the largest absolute total; ties go to the first one seen."""
    totals = category_totals(ex)
    if not totals:
        return "other"
    best = max(totals.items(), key=lambda kv: abs(kv[1]))[0]
    return best if best in CATEGORIES else "other"


def evaluate(claim: Claim, ex: Extraction, duplicate_of: list[str] | None = None,
             text_total: float | None = None) -> Result:
    """Apply the policy.

    `text_total` is the TOTAL parsed deterministically from the PDF text. When present it is
    the source of truth for the amount, so a model misreading the number cannot change it.
    """
    findings: list[Finding] = []
    notes: list[str] = []  # positive confirmations for the approved case
    category = primary_category(ex)
    totals = category_totals(ex)
    doc_total = text_total if text_total is not None else ex.total_amount
    amount = doc_total if ex.currency == "EUR" else claim.amount_eur

    # --- Sanity check of the AI extraction ------------------------------------------
    items_sum = sum(i.amount for i in ex.line_items)
    if ex.line_items and abs(items_sum - doc_total) > AMOUNT_TOLERANCE:
        findings.append(Finding(
            MANUAL_REVIEW,
            f"Extracted line items add up to {items_sum:.2f} EUR, not the document total {doc_total:.2f} EUR.",
            "verify the line items and category against the PDF",
        ))

    # --- Rule 9: duplicate submission -------------------------------------------
    if duplicate_of:
        others = ", ".join(f"#{i}" for i in duplicate_of)
        findings.append(Finding(
            MANUAL_REVIEW,
            f"The same document was also submitted in claim {others}.",
            f"confirm it is not being reimbursed twice and reject all but one claim ({others})",
            blocking=True,
        ))

    # --- Rule 10: credit note ------------------------------------------------------
    if doc_total < 0 or claim.amount_eur < 0 or ex.document_type == "credit_note":
        findings.append(Finding(
            MANUAL_REVIEW,
            f"The document is a credit note ({doc_total:.2f} EUR), i.e. money returned, not an expense.",
            "match it to the original expense claim and deduct it instead of paying it out",
            blocking=True,
        ))

    # --- Currency --------------------------------------------------------------------
    if ex.currency != "EUR":
        findings.append(Finding(
            MANUAL_REVIEW,
            f"The document is in {ex.currency}, not EUR.",
            f"convert {doc_total:.2f} {ex.currency} to EUR at the transaction date rate",
        ))

    # --- Rule 8: claimed amount must match the document ------------------------------
    if ex.currency == "EUR" and abs(claim.amount_eur - doc_total) > AMOUNT_TOLERANCE:
        findings.append(Finding(
            MANUAL_REVIEW,
            f"Claimed {claim.amount_eur:.2f} EUR but the document total is {doc_total:.2f} EUR.",
            "ask the employee to explain the difference or attach the correct document",
        ))

    # --- Rule 5: alcohol -------------------------------------------------------------
    alcohol = sum(i.amount for i in ex.line_items if i.is_alcohol)
    if alcohol > 0:
        names = ", ".join(i.description for i in ex.line_items if i.is_alcohol)
        if alcohol >= doc_total - AMOUNT_TOLERANCE:
            findings.append(Finding(REJECTED, f"The receipt contains only alcohol ({names}), which is not reimbursed."))
        else:
            findings.append(Finding(
                MANUAL_REVIEW,
                f"The receipt includes alcohol ({names}, {alcohol:.2f} EUR), which is not reimbursed.",
                f"reimburse at most {doc_total - alcohol:.2f} EUR (the non-alcohol part)",
            ))

    # --- Rule 6: personal expenses ---------------------------------------------------
    personal = sum(i.amount for i in ex.line_items if i.is_personal)
    if personal > 0 or ex.business_purpose == "personal":
        names = ", ".join(i.description for i in ex.line_items if i.is_personal) or ex.business_purpose_note
        if personal >= doc_total / 2 or ex.business_purpose == "personal":
            findings.append(Finding(REJECTED, f"Personal expense, not reimbursed: {names}."))
        else:
            findings.append(Finding(
                MANUAL_REVIEW,
                f"Part of the document looks personal ({names}, {personal:.2f} EUR).",
                f"reimburse only the business part ({doc_total - personal:.2f} EUR) if confirmed",
            ))

    # --- Claim vs document consistency -----------------------------------------------
    if not ex.description_matches_document and ex.business_purpose != "personal":
        findings.append(Finding(
            MANUAL_REVIEW,
            f"The claim description does not match the document: {ex.mismatch_note}",
            "verify with the employee what was actually purchased",
        ))

    # --- Rule 2 + 7: business purpose (public transport is always approved) ---------
    public_transport = category == "transport" and not ex.taxi
    if not public_transport and ex.business_purpose in {"missing", "doubtful"}:
        note = ex.business_purpose_note.strip().rstrip(".")
        if ex.business_purpose == "missing":
            msg = f"No clear business purpose is given ({note})"
            check = "ask the employee for the business purpose and what exactly was bought"
        else:
            msg = f"The stated business purpose is doubtful ({note})"
            check = "confirm the business purpose with the employee or their manager"
        if ex.taxi:
            msg += "; taxi is only reimbursed for business"
        findings.append(Finding(MANUAL_REVIEW, msg.rstrip(".") + ".", check))
    elif public_transport:
        notes.append("public transport is always reimbursed")
    elif ex.taxi:
        notes.append("taxi ride for a business purpose")

    # --- Rule 1: meals -----------------------------------------------------------------
    meal_total = totals.get("meal", 0.0)
    if meal_total > 0 and alcohol < doc_total - AMOUNT_TOLERANCE:
        if ex.client_meal:
            if not ex.client_name:
                findings.append(Finding(
                    MANUAL_REVIEW,
                    "Client meal without the client's name.",
                    "ask the employee for the client's name",
                ))
            limit, label = CLIENT_MEAL_LIMIT, f"client meal limit ({ex.client_name or 'client not named'})"
        else:
            limit, label = MEAL_LIMIT, "meal limit"
        if meal_total > limit + AMOUNT_TOLERANCE:
            findings.append(Finding(
                REJECTED, f"Meal of {meal_total:.2f} EUR exceeds the {limit:.0f} EUR {label.split(' (')[0]}."
            ))
        else:
            notes.append(f"meal of {meal_total:.2f} EUR is within the {limit:.0f} EUR {label}")

    # --- Rule 3: accommodation -------------------------------------------------------
    acc_total = totals.get("accommodation", 0.0)
    if acc_total > 0:
        nights = max(1, ex.accommodation_nights)
        per_night = acc_total / nights
        if per_night > ACCOMMODATION_PER_NIGHT_LIMIT + AMOUNT_TOLERANCE:
            findings.append(Finding(
                REJECTED,
                f"Accommodation costs {per_night:.2f} EUR per night ({nights} night(s)), "
                f"above the {ACCOMMODATION_PER_NIGHT_LIMIT:.0f} EUR per night limit.",
            ))
        else:
            notes.append(f"{per_night:.2f} EUR per night is within the {ACCOMMODATION_PER_NIGHT_LIMIT:.0f} EUR limit")

    # --- Rule 4: equipment, software, services ---------------------------------------
    if category in {"equipment", "software", "services"}:
        if doc_total > PURCHASE_REVIEW_THRESHOLD + AMOUNT_TOLERANCE:
            findings.append(Finding(
                MANUAL_REVIEW,
                f"{category.capitalize()} purchase of {doc_total:.2f} EUR is above the "
                f"{PURCHASE_REVIEW_THRESHOLD:.0f} EUR approval limit.",
                "confirm the purchase was pre-approved and is needed for work",
            ))
        elif doc_total > 0:
            notes.append(f"{category} purchase of {doc_total:.2f} EUR is within the {PURCHASE_REVIEW_THRESHOLD:.0f} EUR limit")

    # --- AI second opinion ----------------------------------------------------------
    # The rules never approve something the AI reviewer objects to: escalate to a human.
    if decide(findings) == APPROVED and ex.recommended_decision in {REJECTED, MANUAL_REVIEW}:
        reason = ex.recommendation_reason.strip().rstrip(".")
        findings.append(Finding(
            MANUAL_REVIEW,
            f"The rules found no violation, but the AI reviewer recommends {ex.recommended_decision}: {reason}.",
            "decide whether the AI reviewer's concern is valid",
        ))

    decision = decide(findings)
    reasoning = build_reasoning(decision, ex, findings, notes)
    return Result(claim.id, category, round(amount, 2), decision, reasoning, findings)


def decide(findings: list[Finding]) -> str:
    if any(f.blocking for f in findings):
        return MANUAL_REVIEW
    if any(f.severity == REJECTED for f in findings):
        return REJECTED
    if any(f.severity == MANUAL_REVIEW for f in findings):
        return MANUAL_REVIEW
    return APPROVED


def build_reasoning(decision: str, ex: Extraction, findings: list[Finding], notes: list[str]) -> str:
    summary = ex.document_summary.strip().rstrip(".")
    if decision == APPROVED:
        detail = "; ".join(notes) if notes else "no policy rule is violated"
        return f"{summary}. Approved: {detail}."
    if decision == REJECTED:
        reasons = " ".join(f.message for f in findings if f.severity == REJECTED)
        return f"{summary}. {reasons}"
    reasons = " ".join(f.message for f in findings)
    checks = "; ".join(f.check for f in findings if f.check)
    return f"{reasons} Reviewer should check: {checks}."
