"""Audit pipeline: RECEIVE -> CHECKLIST -> AI CHECK -> (optional JUDGE) -> DECIDE -> REPORT.

Invariants enforced here (and property-tested in tests/test_invariants.py):
  1. Totality      every input record -> exactly one of {verdict, exact duplicate, rejected}
  2. Fail closed   detector error / missing data / grey-zone score -> NEEDS_REVIEW, never OK
  3. Escalation    later tiers only ADD findings; nothing removes a rule violation
  4. Determinism   same input + policy + model -> same verdicts, regardless of input order
  5. Evidence      every turn-level finding cites a real turn (redacted text of that turn)
  6. Auditability  every verdict carries policy and model version stamps
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Sequence

from .classifier import LABELS, SemanticClassifier
from .judge import Judge, NullJudge
from .models import Call, Decision, Finding, FindingStatus, RejectedRecord, Severity, Speaker, Verdict
from .normalize import MAX_CHARS
from .policy import Policy
from .rules import PER_CALL_RULES, REGISTRY, FrequencyTracker, evidence_of

log = logging.getLogger(__name__)

_UNCERTAINTY_WEIGHT = {FindingStatus.ERROR: 1.0, FindingStatus.UNVERIFIABLE: 0.6}


# ------------------------------------------------------------------ decision
def decide(call_id: str, findings: list[Finding], policy_stamp: str, model_version: str, source: str = "") -> Verdict:
    violations = [f for f in findings if f.status == FindingStatus.VIOLATION]
    review = [f for f in findings if f.status != FindingStatus.VIOLATION]
    if violations:
        decision = Decision.VIOLATION
        max_sev = max(f.severity for f in violations)
    elif review:
        decision = Decision.NEEDS_REVIEW
        max_sev = max(f.severity for f in review)
    else:
        decision = Decision.OK
        max_sev = Severity.INFO
    priority = 0.0
    for f in review:
        w = f.score if (f.status == FindingStatus.UNCERTAIN and f.score is not None) else _UNCERTAINTY_WEIGHT.get(f.status, 0.5)
        priority = max(priority, (int(f.severity) / 4.0) * w)
    return Verdict(
        call_id=call_id, decision=decision, max_severity=max_sev,
        findings=sorted(findings, key=lambda f: (-int(f.severity), f.rule_id, f.turn_idx if f.turn_idx is not None else -1)),
        review_reasons=[f"{f.rule_id}: {f.detail}" for f in review],
        review_priority=priority, policy_version=policy_stamp, model_version=model_version, source=source,
    )


# ------------------------------------------------------------------ auditor
class Auditor:
    def __init__(self, policy: Policy, classifier: Optional[SemanticClassifier], judge: Optional[Judge] = None):
        self.policy = policy
        self.clf = classifier
        self.judge = judge or NullJudge()
        self.model_version = (classifier.version if classifier else "none") + f"|judge={self.judge.name}"
        labels_cfg = policy.model.get("labels", {})
        self.thresholds = {l: (float(labels_cfg[l]["low"]), float(labels_cfg[l]["high"]), Severity[labels_cfg[l]["severity"].upper()])
                           for l in LABELS if l in labels_cfg}

    # --- tier 0
    def _rules(self, call: Call) -> list[Finding]:
        out: list[Finding] = []
        for rid in PER_CALL_RULES:
            if not self.policy.enabled(rid):
                continue
            try:
                out.extend(REGISTRY[rid](call, self.policy))
            except Exception as e:  # fail closed: a crashing rule forces human review
                log.exception("rule %s crashed on %s", rid, call.call_id)
                out.append(Finding(rid, Severity.HIGH, FindingStatus.ERROR, f"rule crashed: {type(e).__name__}", tier="system"))
        oversized = [t for t in call.turns if len(t.text) > MAX_CHARS]
        if oversized:
            out.append(Finding("oversized_turn", Severity.MEDIUM, FindingStatus.UNVERIFIABLE,
                               f"{len(oversized)} turn(s) longer than {MAX_CHARS} chars were only partially analysed",
                               turn_idx=oversized[0].idx, evidence=evidence_of(oversized[0]), tier="system"))
        return out

    # --- tier 1 (batched across calls)
    def _model(self, calls: Sequence[Call]) -> list[list[Finding]]:
        per_call: list[list[Finding]] = [[] for _ in calls]
        if not self.thresholds:
            return per_call
        index, ctxs, texts = [], [], []
        n_ctx = int(self.policy.model.get("context_turns", 1))
        for ci, call in enumerate(calls):
            for t in call.turns:
                if t.speaker == Speaker.CUSTOMER:
                    continue
                prev = [p.text for p in call.turns[max(0, t.idx - n_ctx):t.idx] if p.speaker == Speaker.CUSTOMER]
                index.append((ci, t))
                ctxs.append(" ".join(prev))
                texts.append(t.text)
        if not texts:
            return per_call
        if self.clf is None:
            for ci, call in enumerate(calls):
                per_call[ci].append(Finding("model_unavailable", Severity.HIGH, FindingStatus.ERROR,
                                            "semantic classifier not loaded: threats/abuse/false claims unchecked", tier="system"))
            return per_call
        try:
            scores = self.clf.predict_batch(ctxs, texts)
        except Exception as e:
            log.exception("classifier failed")
            for ci in range(len(calls)):
                per_call[ci].append(Finding("model_error", Severity.HIGH, FindingStatus.ERROR, f"classifier crashed: {type(e).__name__}", tier="system"))
            return per_call
        for row, (ci, turn) in enumerate(index):
            for li, label in enumerate(LABELS):
                if label not in self.thresholds:
                    continue
                low, high, sev = self.thresholds[label]
                s = float(scores[row, li])
                if s >= high:
                    per_call[ci].append(Finding(f"model:{label}", sev, FindingStatus.VIOLATION,
                                                f"{label.replace('_', ' ')} detected (p={s:.2f})", turn.idx, evidence_of(turn), round(s, 4), tier="model"))
                elif s >= low:
                    per_call[ci].append(Finding(f"model:{label}", sev, FindingStatus.UNCERTAIN,
                                                f"possible {label.replace('_', ' ')} (p={s:.2f}, grey zone {low:.2f}-{high:.2f})",
                                                turn.idx, evidence_of(turn), round(s, 4), tier="model"))
        return per_call

    def audit_chunk(self, calls: Sequence[Call]) -> list[Verdict]:
        t0 = time.perf_counter()
        rule_findings, rule_ms = [], []
        for c in calls:
            s = time.perf_counter()
            rule_findings.append(self._rules(c))
            rule_ms.append((time.perf_counter() - s) * 1000)
        m0 = time.perf_counter()
        model_findings = self._model(calls)
        model_ms = (time.perf_counter() - m0) * 1000 / max(1, len(calls))
        verdicts = []
        for c, rf, mf, rms in zip(calls, rule_findings, model_findings, rule_ms):
            findings = rf + mf
            try:
                # escalation only: the judge gets a read-only snapshot and can only ADD findings
                findings = findings + list(self.judge.review(c, tuple(findings)))
            except Exception as e:
                findings.append(Finding("judge_error", Severity.MEDIUM, FindingStatus.ERROR, f"judge crashed: {type(e).__name__}", tier="system"))
            v = decide(c.call_id, findings, self.policy.stamp, self.model_version, c.source)
            v.latency_ms = rms + model_ms
            verdicts.append(v)
        log.debug("chunk of %d audited in %.1f ms", len(calls), (time.perf_counter() - t0) * 1000)
        return verdicts


# ------------------------------------------------------------------ parallel workers
_WORKER: Optional[Auditor] = None


def _init_worker(policy_path: Optional[str], model_path: Optional[str]) -> None:
    global _WORKER
    _WORKER = build_auditor(policy_path, model_path)


def _work(calls: list[Call]) -> list[Verdict]:
    assert _WORKER is not None
    return _WORKER.audit_chunk(calls)


def build_auditor(policy_path: Optional[str], model_path: Optional[str], judge: Optional[Judge] = None) -> Auditor:
    policy = Policy.load(policy_path)
    clf = None
    if model_path and Path(model_path).exists():
        try:
            clf = SemanticClassifier.load(Path(model_path))
        except Exception:
            log.exception("could not load model %s; running fail-closed without it", model_path)
    return Auditor(policy, clf, judge)


# ------------------------------------------------------------------ run
@dataclass
class RunResult:
    verdicts: list[Verdict] = field(default_factory=list)
    rejected: list[RejectedRecord] = field(default_factory=list)
    duplicates: list[dict] = field(default_factory=list)
    n_input: int = 0
    wall_seconds: float = 0.0

    def counts(self) -> dict:
        return dict(Counter(v.decision.value for v in self.verdicts))


def _chunks(it: Iterable[Call], size: int) -> Iterator[list[Call]]:
    buf: list[Call] = []
    for c in it:
        buf.append(c)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def run(records: Iterable, auditor: Auditor, workers: int = 1, chunk_size: int = 256,
        policy_path: Optional[str] = None, model_path: Optional[str] = None,
        progress: Optional[Callable[[int, int], None]] = None) -> RunResult:
    """Consume a stream of Call/RejectedRecord, return all outcomes."""
    t0 = time.perf_counter()
    res = RunResult()
    seen: dict[str, str] = {}            # call_id -> content hash
    conflicts: set[str] = set()
    freq = FrequencyTracker(auditor.policy)

    def accepted() -> Iterator[Call]:
        for rec in records:
            res.n_input += 1
            if isinstance(rec, RejectedRecord):
                res.rejected.append(rec)
                continue
            call: Call = rec
            prev = seen.get(call.call_id)
            if prev is not None:
                if prev == call.content_hash:
                    res.duplicates.append({"call_id": call.call_id, "source": call.source, "reason": "exact duplicate (same id, same content): audited once"})
                    continue
                # same id, different payload: audit it too, under a disambiguated id, and flag both
                conflicts.add(call.call_id)
                n = sum(1 for k in seen if k == call.call_id or k.startswith(call.call_id + "#")) + 1
                call = Call(**{**call.__dict__, "call_id": f"{call.call_id}#{n}"})
            seen[call.call_id] = call.content_hash
            freq.observe(call)
            yield call

    stream = _chunks(accepted(), chunk_size)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(policy_path, model_path)) as ex:
            for verdicts in ex.map(_work, stream):
                res.verdicts.extend(verdicts)
                if progress:
                    progress(len(res.verdicts), len(res.rejected))
    else:
        for chunk in stream:
            res.verdicts.extend(auditor.audit_chunk(chunk))
            if progress:
                progress(len(res.verdicts), len(res.rejected))

    # second pass: cross-call rules + conflict flags (order-independent)
    freq_findings = freq.findings()
    for i, v in enumerate(res.verdicts):
        extra: list[Finding] = []
        base_id = v.call_id.split("#")[0]
        if v.call_id in freq_findings:
            extra.append(freq_findings[v.call_id])
        if base_id in conflicts:
            extra.append(Finding("conflicting_duplicate", Severity.MEDIUM, FindingStatus.UNVERIFIABLE,
                                 f"call id '{base_id}' was received with different content more than once", tier="system"))
        if extra:
            nv = decide(v.call_id, v.findings + extra, v.policy_version, v.model_version, v.source)
            nv.latency_ms = v.latency_ms
            res.verdicts[i] = nv
    res.wall_seconds = time.perf_counter() - t0
    return res


def write_outputs(res: RunResult, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "verdicts.jsonl").open("w", encoding="utf-8") as fh:
        for v in res.verdicts:
            fh.write(json.dumps(v.to_dict(), ensure_ascii=False) + "\n")
    queue = sorted((v for v in res.verdicts if v.decision == Decision.NEEDS_REVIEW), key=lambda v: (-v.review_priority, v.call_id))
    with (out_dir / "review_queue.jsonl").open("w", encoding="utf-8") as fh:
        for rank, v in enumerate(queue, 1):
            d = v.to_dict()
            d["rank"] = rank
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    with (out_dir / "rejected.jsonl").open("w", encoding="utf-8") as fh:
        for r in res.rejected:
            fh.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
    with (out_dir / "duplicates.jsonl").open("w", encoding="utf-8") as fh:
        for d in res.duplicates:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    rule_hits = Counter(f.rule_id for v in res.verdicts for f in v.findings if f.status == FindingStatus.VIOLATION)
    lat = sorted(v.latency_ms for v in res.verdicts)

    def pct(p: float) -> float:
        return round(lat[min(len(lat) - 1, int(p * len(lat)))], 3) if lat else 0.0

    summary = {
        "input_records": res.n_input,
        "audited_calls": len(res.verdicts),
        "exact_duplicates": len(res.duplicates),
        "rejected_records": len(res.rejected),
        "accounted_for": len(res.verdicts) + len(res.duplicates) + len(res.rejected) == res.n_input,
        "decisions": res.counts(),
        "review_rate": round(sum(1 for v in res.verdicts if v.decision == Decision.NEEDS_REVIEW) / max(1, len(res.verdicts)), 4),
        "violations_by_rule": dict(rule_hits.most_common()),
        "latency_ms_per_call": {"p50": pct(0.50), "p95": pct(0.95), "p99": pct(0.99)},
        "wall_seconds": round(res.wall_seconds, 3),
        "calls_per_second": round(len(res.verdicts) / res.wall_seconds, 1) if res.wall_seconds else None,
        "policy_version": res.verdicts[0].policy_version if res.verdicts else None,
        "model_version": res.verdicts[0].model_version if res.verdicts else None,
        "cpu_count": os.cpu_count(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
