"""Loading of claims, PDF documents and the expense policy."""
from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pdfplumber


@dataclass
class Claim:
    id: str
    employee: str
    submitted_date: str
    amount_eur: float
    description: str
    document: str


@dataclass
class Document:
    filename: str
    text: str
    file_sha256: str
    pdf_bytes: bytes

    @property
    def content_fingerprint(self) -> str:
        """Hash of the normalised text, so re-exported copies of the same receipt still match."""
        normalised = re.sub(r"\s+", " ", self.text).strip().lower()
        return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


_TOTAL_RE = re.compile(r"^\s*TOTAL\s+(-?\d[\d,]*\.\d{2})\s*EUR\b", re.IGNORECASE | re.MULTILINE)


def parse_total(text: str) -> float | None:
    """Deterministically read the 'TOTAL x EUR' line; None if absent or ambiguous."""
    values = {float(m.group(1).replace(",", "")) for m in _TOTAL_RE.finditer(text)}
    return values.pop() if len(values) == 1 else None


def load_claims(path: Path) -> list[Claim]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [
            Claim(
                id=row["id"].strip(),
                employee=row["employee"].strip(),
                submitted_date=row["submitted_date"].strip(),
                amount_eur=float(row["amount_eur"]),
                description=row["description"].strip(),
                document=row["document"].strip(),
            )
            for row in csv.DictReader(f)
        ]


def load_document(path: Path) -> Document:
    data = path.read_bytes()
    with pdfplumber.open(path) as pdf:
        text = "\n".join((page.extract_text() or "") for page in pdf.pages).strip()
    return Document(
        filename=path.name,
        text=text,
        file_sha256=hashlib.sha256(data).hexdigest(),
        pdf_bytes=data,
    )


def load_policy(path: Path) -> str:
    return path.read_text(encoding="utf-8")
