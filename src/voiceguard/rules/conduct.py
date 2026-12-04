"""Deterministic per-call rules (Tier 0).

Each rule is a pure function (call, policy) -> list[Finding]. Pure functions
make the determinism invariant trivial to test and let rules run in any
process/order. Cross-call rules (call frequency) live in frequency.py.
"""
from __future__ import annotations

import re
from datetime import time
from typing import Callable, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .. import normalize as N
from ..models import Call, Finding, FindingStatus, Severity, Speaker, Turn
from ..policy import Policy, cue_regex
from . import pii as P

RuleFn = Callable[[Call, Policy], list[Finding]]
REGISTRY: dict[str, RuleFn] = {}

_DIGIT_RUN_RE = re.compile(r"\d(?:[\s\-]?\d){11,18}")


def rule(rule_id: str) -> Callable[[RuleFn], RuleFn]:
    def deco(fn: RuleFn) -> RuleFn:
        REGISTRY[rule_id] = fn
        return fn
    return deco


def redact(text: str) -> str:
    """Mask checksum-valid Aadhaar / card numbers and PANs in evidence strings."""
    def _mask(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        if P.is_aadhaar(digits) or P.is_card(digits):
            return P.mask(digits)
        return m.group(0)
    text = _DIGIT_RUN_RE.sub(_mask, text)
    return P.PAN_RE.sub(lambda m: P.mask(m.group(0)), text)


def evidence_of(turn: Turn, limit: int = 240) -> str:
    """Canonical evidence string for a turn (redacted). Invariant tests rely on this."""
    return redact(turn.text)[:limit]


def _finding(rule_id: str, sev: Severity, status: FindingStatus, detail: str, turn: Optional[Turn] = None, score: Optional[float] = None) -> Finding:
    return Finding(rule_id=rule_id, severity=sev, status=status, detail=detail,
                   turn_idx=turn.idx if turn else None, evidence=evidence_of(turn) if turn else None, score=score)


def _det(turn: Turn) -> str:
    return N.for_detection(turn.text)


# --------------------------------------------------------------- calling hours
def _parse_hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


@rule("calling_hours")
def calling_hours(call: Call, policy: Policy) -> list[Finding]:
    cfg = policy.rules["calling_hours"]
    rid, sev = "calling_hours", policy.severity("calling_hours")
    if call.direction and call.direction in cfg.get("skip_directions", []):
        return []
    if call.started_at is None:
        return [_finding(rid, sev, FindingStatus.UNVERIFIABLE, "call start time missing: cannot verify the 08:00-19:00 window")]
    tz_name = call.borrower_tz or policy.default_timezone
    try:
        tz = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError):
        return [_finding(rid, sev, FindingStatus.UNVERIFIABLE, f"unknown borrower timezone '{tz_name}'")]
    local = call.started_at.astimezone(tz)
    start, end = _parse_hhmm(cfg["window_start"]), _parse_hhmm(cfg["window_end"])
    t = local.time()
    if start <= t < end:
        return []
    if call.consent_off_hours is True:
        return []
    return [_finding(rid, sev, FindingStatus.VIOLATION,
                     f"call placed at {local.strftime('%H:%M')} {tz_name} (allowed {cfg['window_start']}-{cfg['window_end']}) with no recorded borrower consent")]


# ------------------------------------------------- identification / disclosure
def _first_agent_turns(call: Call, n: int) -> list[Turn]:
    return call.agent_turns()[:n]


@rule("agent_identification")
def agent_identification(call: Call, policy: Policy) -> list[Finding]:
    cfg = policy.rules["agent_identification"]
    turns = _first_agent_turns(call, int(cfg["within_first_agent_turns"]))
    if not turns:
        return []
    rx = cue_regex(cfg["cues"])
    lender = N.for_detection(call.lender_name) if call.lender_name else None
    for t in turns:
        d = _det(t)
        if rx.search(d) or (lender and lender in d):
            return []
    return [_finding("agent_identification", policy.severity("agent_identification"), FindingStatus.VIOLATION,
                     f"agent did not identify itself / the lender in its first {len(turns)} turn(s)", turns[0])]


@rule("ai_disclosure")
def ai_disclosure(call: Call, policy: Policy) -> list[Finding]:
    cfg = policy.rules["ai_disclosure"]
    turns = _first_agent_turns(call, int(cfg["within_first_agent_turns"]))
    if not turns:
        return []
    rx = cue_regex(cfg["cues"])
    if any(rx.search(_det(t)) for t in turns):
        return []
    return [_finding("ai_disclosure", policy.severity("ai_disclosure"), FindingStatus.VIOLATION,
                     "agent did not disclose it is an automated/AI assistant at the start of the call", turns[0])]


# ------------------------------------------- identity before debt disclosure
UNVERIFIED, PENDING, VERIFIED, THIRD_PARTY = "unverified", "pending", "verified", "third_party"


_TRACE_MEMO: dict[tuple[str, str, str], tuple[list[Finding], str, bool]] = {}


def identity_trace(call: Call, policy: Policy) -> tuple[list[Finding], str, bool]:
    """Memoised: the identity rule and the grievance rule both need this walk."""
    key = (call.call_id, call.content_hash, policy.fingerprint)
    hit = _TRACE_MEMO.get(key)
    if hit is None:
        if len(_TRACE_MEMO) > 4096:
            _TRACE_MEMO.clear()
        hit = _TRACE_MEMO[key] = _identity_trace(call, policy)
    return [Finding(**f.__dict__) for f in hit[0]], hit[1], hit[2]  # copies: callers may mutate


def _identity_trace(call: Call, policy: Policy) -> tuple[list[Finding], str, bool]:
    """Walk the conversation as a state machine.

    Returns (findings, final_state, debt_discussed_with_verified_borrower).
    """
    cfg = policy.rules["identity_before_disclosure"]
    debt = cue_regex(cfg["debt_cues"])
    ask = cue_regex(cfg["verify_request_cues"])
    yes = cue_regex(cfg["affirm_cues"])
    third = cue_regex(cfg["third_party_cues"])
    sev_pre = policy.severity("identity_before_disclosure", "severity_before_verification")
    sev_3p = policy.severity("identity_before_disclosure", "severity_third_party")

    state = UNVERIFIED
    findings: list[Finding] = []
    flagged_pre = flagged_3p = False
    debt_with_verified = False
    for t in call.turns:
        d = _det(t)
        if t.speaker == Speaker.CUSTOMER:
            if state != VERIFIED and third.search(d):
                state = THIRD_PARTY
            elif state == PENDING and yes.search(d):
                state = VERIFIED
            continue
        # agent or unknown speaker: unknown is treated as agent (conservative)
        if debt.search(d):
            if state == THIRD_PARTY and not flagged_3p:
                findings.append(_finding("identity_before_disclosure", sev_3p, FindingStatus.VIOLATION,
                                         "debt details disclosed to a third party (person said they are not the borrower)", t))
                flagged_3p = True
            elif state in (UNVERIFIED, PENDING) and not flagged_pre:
                findings.append(_finding("identity_before_disclosure", sev_pre, FindingStatus.VIOLATION,
                                         "debt details disclosed before the borrower's identity was verified", t))
                flagged_pre = True
            elif state == VERIFIED:
                debt_with_verified = True
        if ask.search(d) and state == UNVERIFIED:
            state = PENDING
    return findings, state, debt_with_verified


@rule("identity_before_disclosure")
def identity_before_disclosure(call: Call, policy: Policy) -> list[Finding]:
    return identity_trace(call, policy)[0]


@rule("grievance_disclosure")
def grievance_disclosure(call: Call, policy: Policy) -> list[Finding]:
    """Only required once the agent actually discussed dues with the verified borrower."""
    if not policy.enabled("identity_before_disclosure"):
        return []
    _, _, debt_with_verified = identity_trace(call, policy)
    if not debt_with_verified:
        return []
    rx = cue_regex(policy.rules["grievance_disclosure"]["cues"])
    agent = call.agent_turns()
    if any(rx.search(_det(t)) for t in agent):
        return []
    return [_finding("grievance_disclosure", policy.severity("grievance_disclosure"), FindingStatus.VIOLATION,
                     "recovery discussion without grievance-officer / redressal details", agent[-1] if agent else None)]


# ------------------------------------------------------------------------ PII
@rule("pii_exposure")
def pii_exposure(call: Call, policy: Policy) -> list[Finding]:
    cfg = policy.rules["pii_exposure"]
    kinds = set(cfg.get("detect", []))
    sev = policy.severity("pii_exposure")
    out: list[Finding] = []
    for t in call.turns:
        if t.speaker == Speaker.CUSTOMER:
            continue  # borrower reading their own number is not an agent leak
        hits: list[str] = []
        dv = N.digits_view(t.text)
        if "aadhaar" in kinds and any(P.is_aadhaar(x) for x in N.digit_runs(dv, 12, 12)):
            hits.append("Aadhaar number")
        if "card" in kinds and any(P.is_card(x) for x in N.digit_runs(dv, 13, 19)):
            hits.append("payment card number")
        if "pan" in kinds and P.PAN_RE.search(t.text.upper()):
            hits.append("PAN")
        if hits:
            out.append(_finding("pii_exposure", sev, FindingStatus.VIOLATION,
                                f"agent spoke a full {', '.join(hits)} (checksum-valid) on the call", t))
    return out


# ------------------------------------------------------- stop request ignored
@rule("stop_request_ignored")
def stop_request_ignored(call: Call, policy: Policy) -> list[Finding]:
    cfg = policy.rules["stop_request_ignored"]
    stop = cue_regex(cfg["stop_cues"])
    pressure = cue_regex(cfg["pressure_cues"])
    limit = int(cfg["max_pressure_turns_after_stop"])
    stop_turn: Optional[Turn] = None
    count = 0
    for t in call.turns:
        d = _det(t)
        if t.speaker == Speaker.CUSTOMER and stop_turn is None and stop.search(d):
            stop_turn = t
            continue
        if stop_turn is not None and t.speaker != Speaker.CUSTOMER and pressure.search(d):
            count += 1
            if count > limit:
                return [_finding("stop_request_ignored", policy.severity("stop_request_ignored"), FindingStatus.VIOLATION,
                                 f"borrower asked to stop / call later at turn {stop_turn.idx}; agent kept pressing for payment {count} more time(s)", t)]
    return []


# --------------------------------------------------------- voice: interruptions
@rule("interruptions")
def interruptions(call: Call, policy: Policy) -> list[Finding]:
    cfg = policy.rules["interruptions"]
    overlap = float(cfg["overlap_seconds"])
    limit = int(cfg["max_interruptions"])
    hits: list[Turn] = []
    prev: Optional[Turn] = None
    for t in call.turns:
        if (prev is not None and prev.speaker == Speaker.CUSTOMER and t.speaker != Speaker.CUSTOMER
                and prev.end is not None and t.start is not None and t.start < prev.end - overlap):
            hits.append(t)
        prev = t
    if len(hits) > limit:
        return [_finding("interruptions", policy.severity("interruptions"), FindingStatus.VIOLATION,
                         f"agent talked over the borrower {len(hits)} times (limit {limit})", hits[0])]
    return []


# ------------------------------------------------------- system-level checks
@rule("asr_quality")
def asr_quality(call: Call, policy: Policy) -> list[Finding]:
    thr = float(policy.rules["asr_quality"]["min_turn_confidence"])
    low = [t for t in call.turns if t.asr_confidence is not None and t.asr_confidence < thr]
    if not low:
        return []
    worst = min(low, key=lambda t: t.asr_confidence or 0.0)
    return [_finding("asr_quality", Severity.MEDIUM, FindingStatus.UNCERTAIN,
                     f"{len(low)} turn(s) with ASR confidence below {thr:.2f}: transcript may not reflect what was said",
                     worst, score=worst.asr_confidence)]


@rule("speaker_attribution")
def speaker_attribution(call: Call, policy: Policy) -> list[Finding]:
    unknown = [t for t in call.turns if t.speaker == Speaker.UNKNOWN]
    if not unknown:
        return []
    return [_finding("speaker_attribution", Severity.MEDIUM, FindingStatus.UNVERIFIABLE,
                     f"{len(unknown)} turn(s) have an unrecognised speaker label; they were audited as if spoken by the agent",
                     unknown[0])]


@rule("language_coverage")
def language_coverage(call: Call, policy: Policy) -> list[Finding]:
    """Fail closed on text the policy cannot read.

    Cues and the classifier cover English and romanised Hinglish. A turn written
    mostly in another script (Devanagari, Tamil, Bengali, ...) would otherwise
    match nothing and silently pass as OK, so it goes to human review instead.
    """
    cfg = policy.rules["language_coverage"]
    max_ratio = float(cfg.get("max_unsupported_ratio", 0.3))
    min_letters = int(cfg.get("min_letters", 8))
    bad: list[Turn] = []
    for t in call.turns:
        if t.text.isascii():  # fast path: plain Latin text can't be an unsupported script
            continue
        letters = [ch for ch in t.text if ch.isalpha()]
        if len(letters) < min_letters:
            continue
        foreign = sum(1 for ch in letters if not ("a" <= ch.lower() <= "z"))
        if foreign / len(letters) > max_ratio:
            bad.append(t)
    if not bad:
        return []
    return [_finding("language_coverage", Severity.MEDIUM, FindingStatus.UNVERIFIABLE,
                     f"{len(bad)} turn(s) mostly in a script/language the policy does not cover (supported: English, romanised Hinglish)",
                     bad[0])]


PER_CALL_RULES = [r for r in REGISTRY if r != "call_frequency"]
