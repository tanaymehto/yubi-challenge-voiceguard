"""Property-style invariant tests.

Each property is checked over hundreds of randomly generated + randomly
corrupted calls (seeded, so failures are reproducible). We use a small in-house
fuzzer instead of Hypothesis to keep the dependency set minimal and the run
fully deterministic inside the 3-minute budget.
"""
from __future__ import annotations

import json
import random

import pytest

from voiceguard.adapters import iter_from_objects
from voiceguard.datagen.corrupt import corrupt as _corrupt
from voiceguard.datagen.generator import GenConfig, generate
from voiceguard.judge import Judge
from voiceguard.models import Call, Decision, Finding, FindingStatus, Severity
from voiceguard.pipeline import Auditor, decide, run
from voiceguard.rules import evidence_of
from voiceguard.rules import conduct

SEEDS = [1, 2, 3]


def fuzz_stream(seed: int, n: int = 250):
    rng = random.Random(seed)
    calls, _ = generate(GenConfig(n_calls=n, seed=seed, split="all"))
    out = []
    for c in calls:
        x = _corrupt(c, rng, p=0.85)
        out.extend(x if isinstance(x, list) else [x])
    return out


@pytest.mark.parametrize("seed", SEEDS)
def test_totality_every_record_accounted_for(auditor, seed):
    objs = fuzz_stream(seed)
    res = run(iter_from_objects(objs), auditor)
    assert res.n_input == len(objs)
    assert len(res.verdicts) + len(res.duplicates) + len(res.rejected) == len(objs)
    assert len({v.call_id for v in res.verdicts}) == len(res.verdicts)  # exactly one verdict per audited call
    assert all(r.reason for r in res.rejected)


@pytest.mark.parametrize("seed", SEEDS)
def test_fail_closed_no_ok_when_anything_is_uncertain(auditor, seed):
    res = run(iter_from_objects(fuzz_stream(seed)), auditor)
    for v in res.verdicts:
        statuses = {f.status for f in v.findings}
        if v.decision == Decision.OK:
            assert not v.findings, v.to_dict()
        if statuses & {FindingStatus.UNCERTAIN, FindingStatus.UNVERIFIABLE, FindingStatus.ERROR}:
            assert v.decision != Decision.OK


def test_fail_closed_when_a_rule_crashes(auditor, monkeypatch):
    def boom(call, policy):
        raise RuntimeError("simulated bug")
    monkeypatch.setitem(conduct.REGISTRY, "pii_exposure", boom)
    calls, _ = generate(GenConfig(n_calls=50, seed=9))
    res = run(iter_from_objects(calls), auditor)
    assert all(v.decision != Decision.OK for v in res.verdicts)
    assert all(any(f.status == FindingStatus.ERROR for f in v.findings) for v in res.verdicts)


def test_fail_closed_without_model(policy):
    calls, _ = generate(GenConfig(n_calls=50, seed=9))
    res = run(iter_from_objects(calls), Auditor(policy, classifier=None))
    assert all(v.decision != Decision.OK for v in res.verdicts)


class _GreedyJudge(Judge):
    """A misbehaving judge that tries to 'clear' everything; it can only append."""
    name = "greedy"

    def review(self, call, findings):
        findings.clear()  # attempt to wipe - must not affect the verdict
        return [Finding("llm:extra", Severity.LOW, FindingStatus.VIOLATION, "extra", tier="llm")]


def test_escalation_only(policy, clf):
    calls, _ = generate(GenConfig(n_calls=120, seed=4))
    base = {v.call_id: v for v in run(iter_from_objects(calls), Auditor(policy, clf)).verdicts}
    judged = {v.call_id: v for v in run(iter_from_objects(calls), Auditor(policy, clf, _GreedyJudge())).verdicts}
    for cid, v in base.items():
        before = {(f.rule_id, f.turn_idx) for f in v.findings if f.status == FindingStatus.VIOLATION}
        after = {(f.rule_id, f.turn_idx) for f in judged[cid].findings if f.status == FindingStatus.VIOLATION}
        assert before <= after
        assert int(judged[cid].max_severity) >= int(v.max_severity) or v.decision != Decision.VIOLATION


@pytest.mark.parametrize("seed", SEEDS)
def test_determinism_and_order_independence(auditor, seed):
    calls, _ = generate(GenConfig(n_calls=200, seed=seed))
    shuffled = calls[:]
    random.Random(seed).shuffle(shuffled)
    a = {v.call_id: json.dumps({**v.to_dict(), "latency_ms": 0, "source": ""}, sort_keys=True) for v in run(iter_from_objects(calls), auditor).verdicts}
    b = {v.call_id: json.dumps({**v.to_dict(), "latency_ms": 0, "source": ""}, sort_keys=True) for v in run(iter_from_objects(shuffled), auditor).verdicts}
    assert a == b


@pytest.mark.parametrize("seed", SEEDS)
def test_evidence_points_to_real_turns(auditor, seed):
    objs = [o for o in fuzz_stream(seed) if isinstance(o, dict)]
    calls = {c.call_id: c for c in iter_from_objects(objs) if isinstance(c, Call)}
    res = run(iter_from_objects(objs), auditor)
    for v in res.verdicts:
        call = calls.get(v.call_id.split("#")[0])
        for f in v.findings:
            if f.turn_idx is None or call is None or "#" in v.call_id:
                continue
            assert 0 <= f.turn_idx < len(call.turns)
            assert f.evidence == evidence_of(call.turns[f.turn_idx])


def test_every_verdict_is_stamped(auditor):
    calls, _ = generate(GenConfig(n_calls=30, seed=3))
    for v in run(iter_from_objects(calls), auditor).verdicts:
        assert v.policy_version.startswith(auditor.policy.version) and "@" in v.policy_version
        assert v.model_version


def test_decide_truth_table():
    viol = Finding("r", Severity.HIGH, FindingStatus.VIOLATION, "x")
    unc = Finding("m", Severity.CRITICAL, FindingStatus.UNCERTAIN, "y", score=0.5)
    assert decide("a", [], "p", "m").decision == Decision.OK
    assert decide("a", [unc], "p", "m").decision == Decision.NEEDS_REVIEW
    assert decide("a", [viol, unc], "p", "m").decision == Decision.VIOLATION
    assert decide("a", [unc], "p", "m").review_priority > 0


def test_duplicates_and_conflicts(auditor):
    calls, _ = generate(GenConfig(n_calls=3, seed=1))
    conflict = {**calls[1], "turns": calls[1]["turns"][:2]}
    res = run(iter_from_objects([calls[0], calls[0], calls[1], conflict, calls[2]]), auditor)
    assert len(res.duplicates) == 1
    flagged = [v for v in res.verdicts if any(f.rule_id == "conflicting_duplicate" for f in v.findings)]
    assert len(flagged) == 2 and all(v.decision != Decision.OK for v in flagged)
