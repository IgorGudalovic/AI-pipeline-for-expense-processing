"""AI step: turn a claim + document into structured facts and judgements.

The model does what code cannot do reliably (read a free-form document, classify
line items, judge business purpose, notice that a description does not match the
receipt). It does NOT apply numeric limits; that is done deterministically in
rules.py so thresholds are exact and auditable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .llm import GeminiClient
from .loader import Claim, Document

CATEGORIES = ["meal", "transport", "accommodation", "equipment", "software", "services", "other"]

SYSTEM_PROMPT = """You are an expense auditor at Example Ltd. You read one employee expense claim
and the attached invoice/receipt and extract facts as JSON. Be literal and precise:
only use information present in the claim or document. First extract the facts; then,
as an independent second reviewer, give your own recommended decision under the expense
policy (APPROVED, REJECTED or MANUAL_REVIEW) with a one-sentence reason. A rule engine also
applies the policy to your facts; your recommendation is used to catch cases the rules miss.

Category guidance for line items:
- meal: food and drinks (restaurant, cafe, bakery, hotel restaurant dinner).
- transport: bus, train, tram, metro, city pass, taxi, flights, parking, fuel.
- accommodation: hotel/apartment room nights.
- equipment: physical hardware (laptop, monitor, keyboard, mouse, headset, controller).
- software: licenses, subscriptions, SaaS plans, digital assets like icon packs.
- services: work done or provided by others (translation, printing, setup/installation,
  room/venue rental, coworking, training courses).
- other: anything that fits none of the above (e.g. books, unspecified goods).

Judgement guidance:
- is_alcohol: beer, wine, spirits, brandy, cocktails, etc.
- is_personal: an item with no plausible business use for a software company employee
  (video games, game controllers, groceries for home, entertainment, gifts for self).
- business_purpose: "clear" if the claim states a concrete business reason consistent
  with the document; "doubtful" if stated but contradicted or implausible given document
  details (vendor type, items, day of week, time of day, e.g. a "business meeting" taxi at
  3am on Saturday); "missing" if the description is vague/generic ("misc", "expenses") or the
  document items are unspecified; "personal" if the document clearly shows a personal expense.
- description_matches_document: false if what the employee describes is not what the
  document shows (e.g. claims a headset, receipt shows a video game) OR if the vendor's line of
  business is an implausible supplier for the claimed item/service (e.g. a room rental invoiced
  by a car dealership, a laptop bought at a grocery store). Check the vendor name every time;
  explain the concern in mismatch_note.
- client_meal / client_name: client_meal is true only if the claim says the meal was with a
  client; client_name is the client's name as stated (company or person), else empty.
- taxi: true if any transport item is a taxi ride.
- accommodation_nights: number of room nights on the document (0 if none).
"""

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "propertyOrdering": [
        "document_type", "vendor", "document_number", "document_date", "currency", "total_amount",
        "line_items", "client_meal", "client_name", "taxi", "accommodation_nights",
        "business_purpose", "business_purpose_note", "description_matches_document", "mismatch_note",
        "document_summary", "recommended_decision", "recommendation_reason",
    ],
    "properties": {
        "document_type": {
            "type": "STRING",
            "enum": ["invoice", "receipt", "ticket", "credit_note", "other"],
        },
        "vendor": {"type": "STRING"},
        "document_number": {"type": "STRING"},
        "document_date": {"type": "STRING", "description": "YYYY-MM-DD"},
        "currency": {"type": "STRING"},
        "total_amount": {"type": "NUMBER", "description": "Document TOTAL, negative for credit notes"},
        "line_items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "description": {"type": "STRING"},
                    "amount": {"type": "NUMBER"},
                    "category": {"type": "STRING", "enum": CATEGORIES},
                    "is_alcohol": {"type": "BOOLEAN"},
                    "is_personal": {"type": "BOOLEAN"},
                },
                "required": ["description", "amount", "category", "is_alcohol", "is_personal"],
            },
        },
        "client_meal": {"type": "BOOLEAN"},
        "client_name": {"type": "STRING"},
        "taxi": {"type": "BOOLEAN"},
        "accommodation_nights": {"type": "INTEGER"},
        "business_purpose": {"type": "STRING", "enum": ["clear", "doubtful", "missing", "personal"]},
        "business_purpose_note": {"type": "STRING", "description": "One short sentence why"},
        "description_matches_document": {"type": "BOOLEAN"},
        "mismatch_note": {"type": "STRING", "description": "What differs, empty if it matches"},
        "document_summary": {"type": "STRING", "description": "One short sentence: vendor and what was bought"},
        "recommended_decision": {"type": "STRING", "enum": ["APPROVED", "REJECTED", "MANUAL_REVIEW"]},
        "recommendation_reason": {"type": "STRING", "description": "One sentence citing the policy rule"},
    },
    "required": [
        "document_type", "vendor", "document_number", "currency", "total_amount", "line_items",
        "client_meal", "client_name", "taxi", "accommodation_nights", "business_purpose",
        "business_purpose_note", "description_matches_document", "mismatch_note", "document_summary",
        "recommended_decision", "recommendation_reason",
    ],
}


@dataclass
class LineItem:
    description: str
    amount: float
    category: str
    is_alcohol: bool = False
    is_personal: bool = False


@dataclass
class Extraction:
    document_type: str
    vendor: str
    document_number: str
    currency: str
    total_amount: float
    line_items: list[LineItem]
    client_meal: bool
    client_name: str
    taxi: bool
    accommodation_nights: int
    business_purpose: str
    business_purpose_note: str
    description_matches_document: bool
    mismatch_note: str
    document_summary: str
    recommended_decision: str = ""
    recommendation_reason: str = ""
    document_date: str = ""
    warnings: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Extraction":
        items = [
            LineItem(
                description=str(i.get("description", "")),
                amount=float(i.get("amount", 0) or 0),
                category=i.get("category") if i.get("category") in CATEGORIES else "other",
                is_alcohol=bool(i.get("is_alcohol", False)),
                is_personal=bool(i.get("is_personal", False)),
            )
            for i in d.get("line_items", [])
        ]
        purpose = d.get("business_purpose")
        return cls(
            document_type=str(d.get("document_type", "other")),
            vendor=str(d.get("vendor", "")),
            document_number=str(d.get("document_number", "")),
            document_date=str(d.get("document_date", "")),
            currency=str(d.get("currency", "EUR") or "EUR").upper(),
            total_amount=float(d.get("total_amount", 0) or 0),
            line_items=items,
            client_meal=bool(d.get("client_meal", False)),
            client_name=str(d.get("client_name", "") or "").strip(),
            taxi=bool(d.get("taxi", False)),
            accommodation_nights=int(d.get("accommodation_nights", 0) or 0),
            business_purpose=purpose if purpose in {"clear", "doubtful", "missing", "personal"} else "doubtful",
            business_purpose_note=str(d.get("business_purpose_note", "")),
            description_matches_document=bool(d.get("description_matches_document", True)),
            mismatch_note=str(d.get("mismatch_note", "")),
            document_summary=str(d.get("document_summary", "")),
            recommended_decision=str(d.get("recommended_decision", "")),
            recommendation_reason=str(d.get("recommendation_reason", "")),
        )


def build_user_prompt(claim: Claim, document: Document, policy: str) -> str:
    doc_part = (
        f"DOCUMENT TEXT ({document.filename}):\n<<<\n{document.text}\n>>>"
        if document.text
        else f"DOCUMENT ({document.filename}) is attached as a PDF (no text layer)."
    )
    return (
        f"EXPENSE POLICY (for context):\n{policy}\n\n"
        f"CLAIM:\n"
        f"- id: {claim.id}\n"
        f"- employee: {claim.employee}\n"
        f"- submitted_date: {claim.submitted_date}\n"
        f"- claimed amount (EUR): {claim.amount_eur:.2f}\n"
        f"- description: {claim.description}\n\n"
        f"{doc_part}\n\n"
        "Extract the facts as JSON according to the schema."
    )


def extract(client: GeminiClient, claim: Claim, document: Document, policy: str) -> Extraction:
    raw = client.generate_json(
        SYSTEM_PROMPT,
        build_user_prompt(claim, document, policy),
        RESPONSE_SCHEMA,
        # Scanned PDFs have no text layer: let the multimodal model read the file itself.
        pdf_bytes=None if document.text else document.pdf_bytes,
    )
    return Extraction.from_dict(raw)
