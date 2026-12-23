"""Unit tests for the deterministic policy engine (no API calls)."""
import pytest

from expense_pipeline.extraction import Extraction, LineItem
from expense_pipeline.loader import Claim
from expense_pipeline.rules import APPROVED, MANUAL_REVIEW, REJECTED, evaluate, primary_category


def claim(amount, description="Business expense", cid="1"):
    return Claim(cid, "Ana", "2026-12-10", amount, description, "doc.pdf")


def ex(items, total=None, **kw):
    defaults = dict(
        document_type="receipt", vendor="V", document_number="1", currency="EUR",
        total_amount=sum(i.amount for i in items) if total is None else total,
        line_items=items, client_meal=False, client_name="", taxi=False,
        accommodation_nights=0, business_purpose="clear", business_purpose_note="",
        description_matches_document=True, mismatch_note="", document_summary="Summary",
    )
    defaults.update(kw)
    return Extraction(**defaults)


def item(amount, category, **kw):
    return LineItem("x", amount, category, **kw)


def test_meal_within_limit_approved():
    assert evaluate(claim(25), ex([item(25, "meal")])).decision == APPROVED


def test_meal_over_limit_rejected():
    assert evaluate(claim(40), ex([item(40, "meal")])).decision == REJECTED


def test_client_meal_limit_and_name():
    ok = ex([item(60, "meal")], client_meal=True, client_name="Omega Ltd")
    over = ex([item(95, "meal")], client_meal=True, client_name="Delta Ltd")
    no_name = ex([item(60, "meal")], client_meal=True, client_name="")
    assert evaluate(claim(60), ok).decision == APPROVED
    assert evaluate(claim(95), over).decision == REJECTED
    assert evaluate(claim(60), no_name).decision == MANUAL_REVIEW


def test_alcohol_only_rejected():
    e = ex([item(12, "meal", is_alcohol=True), item(10, "meal", is_alcohol=True)],
           client_meal=True, client_name="Beta Ltd")
    assert evaluate(claim(22), e).decision == REJECTED


def test_equipment_threshold_inclusive():
    assert evaluate(claim(200), ex([item(140, "equipment"), item(60, "equipment")])).decision == APPROVED
    assert evaluate(claim(450), ex([item(450, "equipment")])).decision == MANUAL_REVIEW


def test_accommodation_per_night():
    mixed = ex([item(110, "accommodation"), item(20, "meal"), item(10, "transport")], accommodation_nights=1)
    r = evaluate(claim(140), mixed)
    assert (r.category, r.decision) == ("accommodation", APPROVED)
    two_nights = ex([item(150, "accommodation"), item(150, "accommodation")], accommodation_nights=2)
    assert evaluate(claim(300), two_nights).decision == REJECTED


def test_amount_mismatch_manual_review_uses_document_amount():
    r = evaluate(claim(30), ex([item(10, "transport")]))
    assert r.decision == MANUAL_REVIEW and r.amount_eur == 10.0
    assert "Reviewer should check" in r.reasoning


def test_credit_note_manual_review():
    r = evaluate(claim(-20), ex([item(-20, "equipment")], document_type="credit_note"))
    assert r.decision == MANUAL_REVIEW and r.amount_eur == -20.0


def test_duplicate_manual_review():
    r = evaluate(claim(40), ex([item(40, "services")]), duplicate_of=["25"])
    assert r.decision == MANUAL_REVIEW and "#25" in r.reasoning


def test_personal_rejected():
    e = ex([item(60, "equipment", is_personal=True), item(30, "other", is_personal=True)],
           business_purpose="personal", description_matches_document=False)
    assert evaluate(claim(90), e).decision == REJECTED


def test_missing_purpose_manual_review_but_public_transport_always_ok():
    assert evaluate(claim(45), ex([item(45, "other")], business_purpose="missing")).decision == MANUAL_REVIEW
    assert evaluate(claim(30), ex([item(30, "transport")], business_purpose="missing")).decision == APPROVED


def test_taxi_doubtful_purpose_manual_review():
    e = ex([item(12, "transport")], taxi=True, business_purpose="doubtful")
    assert evaluate(claim(12), e).decision == MANUAL_REVIEW


@pytest.mark.parametrize("items,expected", [
    ([item(400, "equipment"), item(100, "software"), item(30, "services")], "equipment"),
    ([item(120, "services"), item(30, "other")], "services"),
    ([], "other"),
])
def test_primary_category(items, expected):
    assert primary_category(ex(items, total=0)) == expected


def test_text_total_overrides_model_total_and_flags_item_mismatch():
    # Model misread the total as 25 but the PDF says 18; items sum to 18.
    r = evaluate(claim(18), ex([item(18, "meal")], total=25), text_total=18.0)
    assert r.amount_eur == 18.0 and r.decision == APPROVED
    # Items do not add up to the document total -> human check.
    r = evaluate(claim(50), ex([item(30, "meal")], total=50), text_total=50.0)
    assert r.decision in (MANUAL_REVIEW, REJECTED)
    assert any("add up" in f.message for f in r.findings)


def test_ai_objection_escalates_approval_but_never_overrides_rules():
    objecting = ex([item(25, "meal")], recommended_decision=REJECTED, recommendation_reason="looks personal")
    assert evaluate(claim(25), objecting).decision == MANUAL_REVIEW
    # AI saying APPROVED cannot rescue a rule violation.
    lenient = ex([item(40, "meal")], recommended_decision=APPROVED)
    assert evaluate(claim(40), lenient).decision == REJECTED
