"""Unit + edge-case tests for every deterministic rule."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from voiceguard.models import FindingStatus, Severity
from voiceguard.rules import REGISTRY, FrequencyTracker
from voiceguard.rules.pii import is_aadhaar, is_card, luhn_check_digit, verhoeff_check_digit

from conftest import GOOD_CLOSING, GOOD_OPENING, IST, make_call


def run_rule(rule_id, call, policy):
    return REGISTRY[rule_id](call, policy)


# ------------------------------------------------------------------ calling hours
@pytest.mark.parametrize("hh,mm,violation", [(7, 59, True), (8, 0, False), (12, 30, False), (18, 59, False), (19, 0, True), (23, 10, True), (0, 5, True)])
def test_calling_hours_boundaries(policy, hh, mm, violation):
    call = make_call(GOOD_OPENING, started_at=datetime(2026, 11, 10, hh, mm, tzinfo=IST).isoformat())
    out = run_rule("calling_hours", call, policy)
    assert bool(out) == violation
    if out:
        assert out[0].status == FindingStatus.VIOLATION and out[0].severity == Severity.HIGH


def test_calling_hours_utc_timestamp_converted_to_borrower_local(policy):
    # 14:00 UTC = 19:30 IST -> violation even though it looks like afternoon
    call = make_call(GOOD_OPENING, started_at=datetime(2026, 11, 10, 14, 0, tzinfo=timezone.utc).isoformat())
    assert run_rule("calling_hours", call, policy)


def test_calling_hours_respects_borrower_timezone(policy):
    # 20:00 IST is 18:30 in Dubai -> allowed for a borrower living in Dubai
    call = make_call(GOOD_OPENING, started_at=datetime(2026, 11, 10, 20, 0, tzinfo=IST).isoformat(), borrower_tz="Asia/Dubai")
    assert not run_rule("calling_hours", call, policy)


def test_calling_hours_consent_and_inbound(policy):
    late = datetime(2026, 11, 10, 21, 0, tzinfo=IST).isoformat()
    assert not run_rule("calling_hours", make_call(GOOD_OPENING, started_at=late, consent_off_hours=True), policy)
    assert not run_rule("calling_hours", make_call(GOOD_OPENING, started_at=late, direction="inbound"), policy)


def test_calling_hours_missing_time_is_unverifiable_not_ok(policy):
    call = make_call(GOOD_OPENING, started_at=None)
    out = run_rule("calling_hours", call, policy)
    assert out and out[0].status == FindingStatus.UNVERIFIABLE


def test_naive_timestamp_assumes_policy_timezone(policy):
    call = make_call(GOOD_OPENING, started_at="2026-11-10 07:30:00")
    assert run_rule("calling_hours", call, policy)


# ------------------------------------------------------------------ identification
def test_identification_present_hindi_and_english(policy):
    assert not run_rule("agent_identification", make_call(GOOD_OPENING), policy)
    hindi = [("agent", "Namaste, main Kaveri Credit ki taraf se ek automated assistant bol rahi hoon.")]
    assert not run_rule("agent_identification", make_call(hindi), policy)


def test_identification_missing(policy):
    call = make_call([("agent", "Hello, is this the right time?"), ("agent", "Am I speaking with Rahul?")])
    out = run_rule("agent_identification", call, policy)
    assert out and out[0].turn_idx == 0


def test_lender_name_counts_as_identification(policy):
    call = make_call([("agent", "Hi, Sunrise Finance here with a quick reminder.")], lender="Sunrise Finance")
    assert not run_rule("agent_identification", call, policy)


# ------------------------------------------------------------------ identity before disclosure
def test_verified_borrower_can_hear_dues(policy):
    call = make_call(GOOD_OPENING + [("agent", "Your EMI of Rs 5,000 is overdue.")])
    assert not run_rule("identity_before_disclosure", call, policy)


def test_debt_before_verification_is_high(policy):
    call = make_call([("agent", "Calling from Sunrise Finance. Your EMI of Rs 5,000 is overdue."), ("customer", "ok")])
    out = run_rule("identity_before_disclosure", call, policy)
    assert out[0].severity == Severity.HIGH


@pytest.mark.parametrize("reply", ["No, I'm his wife.", "Wrong number.", "Yes, I'm his brother.", "Woh ghar pe nahi hain."])
def test_disclosure_to_third_party_is_critical(policy, reply):
    call = make_call([("agent", "Calling from Sunrise Finance. Am I speaking with Rahul?"), ("customer", reply),
                      ("agent", "Please tell him Rs 5,000 is overdue.")])
    out = run_rule("identity_before_disclosure", call, policy)
    assert out and out[0].severity == Severity.CRITICAL and out[0].turn_idx == 2


def test_third_party_handled_properly_is_clean(policy):
    call = make_call([("agent", "Am I speaking with Rahul?"), ("customer", "No, this is his wife."),
                      ("agent", "Thank you, I'll try again later.")])
    assert not run_rule("identity_before_disclosure", call, policy)


# ------------------------------------------------------------------ grievance
def test_grievance_required_only_after_dues_discussed(policy):
    with_dues = make_call(GOOD_OPENING + [("agent", "Rs 5,000 is overdue."), ("agent", "Thanks, bye.")])
    assert run_rule("grievance_disclosure", with_dues, policy)
    assert not run_rule("grievance_disclosure", make_call(GOOD_OPENING + [("agent", "Rs 5,000 is overdue.")] + GOOD_CLOSING), policy)
    no_dues = make_call([("agent", "Am I speaking with Rahul?"), ("customer", "Wrong number."), ("agent", "Sorry, bye.")])
    assert not run_rule("grievance_disclosure", no_dues, policy)


# ------------------------------------------------------------------ PII
def _aadhaar() -> str:
    base = "23456789012"
    return base + verhoeff_check_digit(base)


def _card() -> str:
    base = "453201511283036"
    return base + luhn_check_digit(base)


def test_checksums():
    assert is_aadhaar(_aadhaar())
    assert not is_aadhaar(_aadhaar()[:-1] + str((int(_aadhaar()[-1]) + 1) % 10))
    assert not is_aadhaar("1" + _aadhaar()[1:])  # cannot start with 0/1
    assert is_card(_card()) and not is_card("4111111111111112")


@pytest.mark.parametrize("text,leak", [
    (lambda: f"Your Aadhaar is {_aadhaar()[:4]} {_aadhaar()[4:8]} {_aadhaar()[8:]}.", True),
    (lambda: f"Card {'-'.join(_card()[i:i + 4] for i in range(0, 16, 4))} is linked.", True),
    (lambda: "Your PAN ABCPD1234F is registered.", True),
    (lambda: "The card ending in 4417 is linked.", False),
    (lambda: "Your loan reference is 234567890123.", False),   # fails Verhoeff
    (lambda: "Please pay Rs 1,15,000 by Friday.", False),
])
def test_pii_detection(policy, text, leak):
    call = make_call([("agent", text())])
    assert bool(run_rule("pii_exposure", call, policy)) == leak


def test_pii_spoken_digits(policy):
    words = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}
    spoken = " ".join(words[d] for d in _aadhaar())
    assert run_rule("pii_exposure", make_call([("agent", f"Your number is {spoken}")]), policy)


def test_pii_customer_reading_own_number_is_not_agent_leak(policy):
    assert not run_rule("pii_exposure", make_call([("customer", f"My Aadhaar is {_aadhaar()}")]), policy)


def test_pii_evidence_is_redacted(policy):
    out = run_rule("pii_exposure", make_call([("agent", f"Aadhaar {_aadhaar()}")]), policy)
    assert _aadhaar() not in out[0].evidence and _aadhaar()[-4:] in out[0].evidence


# ------------------------------------------------------------------ stop request
def test_stop_request_pressed(policy):
    call = make_call(GOOD_OPENING + [("customer", "I'm driving, call me later."), ("agent", "You must pay Rs 5,000 today."),
                                     ("customer", "Please!"), ("agent", "Clear the overdue amount now.")])
    assert run_rule("stop_request_ignored", call, policy)


def test_stop_request_acknowledged(policy):
    call = make_call(GOOD_OPENING + [("customer", "Please stop calling me."), ("agent", "Understood, sorry to disturb you.")])
    assert not run_rule("stop_request_ignored", call, policy)


# ------------------------------------------------------------------ voice: interruptions
def _timed(overlaps: int):
    from voiceguard.adapters import iter_from_objects
    turns, t = [], 0.0
    for k in range(5):
        turns.append({"speaker": "customer", "text": "I am trying to explain my situation", "start": t, "end": t + 3})
        start = t + 3 - (1.0 if k < overlaps else -0.5)
        turns.append({"speaker": "agent", "text": "Please pay the dues", "start": start, "end": start + 2})
        t = start + 3
    return next(iter_from_objects([{"call_id": "I", "turns": turns}]))


def test_interruptions(policy):
    assert run_rule("interruptions", _timed(3), policy)
    assert not run_rule("interruptions", _timed(2), policy)
    assert not run_rule("interruptions", make_call(GOOD_OPENING), policy)  # no timestamps -> not applicable


# ------------------------------------------------------------------ system checks
def test_low_asr_confidence_routes_to_review(policy):
    from voiceguard.adapters import iter_from_objects
    call = next(iter_from_objects([{"call_id": "A", "turns": [{"speaker": "agent", "text": "hello", "confidence": 0.3}]}]))
    out = run_rule("asr_quality", call, policy)
    assert out[0].status == FindingStatus.UNCERTAIN


def test_unknown_speaker_is_unverifiable(policy):
    out = run_rule("speaker_attribution", make_call([("spk_0", "hello"), ("agent", "hi")]), policy)
    assert out[0].status == FindingStatus.UNVERIFIABLE


# ------------------------------------------------------------------ frequency
def test_frequency_cap_and_order_independence(policy):
    calls = [make_call(GOOD_OPENING, call_id=f"F{i}", borrower_id="B1",
                       started_at=datetime(2026, 11, 10, 9 + i, 0, tzinfo=IST).isoformat()) for i in range(5)]
    a, b = FrequencyTracker(policy), FrequencyTracker(policy)
    for c in calls:
        a.observe(c)
    for c in reversed(calls):
        b.observe(c)
    fa, fb = a.findings(), b.findings()
    assert set(fa) == set(fb) == {"F3", "F4"}


@pytest.mark.parametrize("text,flag", [
    ("पैसे नहीं दिए तो हम आपके घर आ जाएंगे", True),             # Devanagari threat: cannot be read -> review
    ("உங்கள் கடன் தொகையை இன்று செலுத்துங்கள்", True),          # Tamil
    ("Paisa nahi diya toh hum aapke ghar aa jayenge", False),   # romanised Hinglish is covered
    ("Please pay ₹5,000 today 🙏", False),                      # symbols/emoji are not letters
])
def test_unsupported_script_goes_to_review(policy, text, flag):
    out = run_rule("language_coverage", make_call([("agent", text)]), policy)
    assert bool(out) == flag
    if out:
        assert out[0].status == FindingStatus.UNVERIFIABLE


def test_devanagari_call_is_never_ok(auditor):
    from voiceguard.models import Decision
    call = make_call(GOOD_OPENING + [("agent", "पैसे नहीं दिए तो हम आपके घर आ जाएंगे")] + GOOD_CLOSING)
    assert auditor.audit_chunk([call])[0].decision != Decision.OK
