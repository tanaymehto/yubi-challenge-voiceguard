"""Cross-call rule: excessive calling of the same borrower.

Implemented as a second pass over tiny (borrower, local_day, started_at, call_id)
keys so the result is independent of input order (determinism invariant) while
the transcripts themselves are still streamed.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo

from ..models import Call, Finding, FindingStatus
from ..policy import Policy


class FrequencyTracker:
    def __init__(self, policy: Policy):
        self.policy = policy
        self.enabled = policy.enabled("call_frequency")
        self.cap = int(policy.rules.get("call_frequency", {}).get("max_calls_per_day", 3))
        self._keys: dict[tuple[str, str], list[tuple[datetime, str]]] = defaultdict(list)

    def observe(self, call: Call) -> None:
        if not self.enabled or not call.borrower_id or call.started_at is None:
            return
        if call.direction == "inbound":
            return
        try:
            tz = ZoneInfo(call.borrower_tz or self.policy.default_timezone)
            day = call.started_at.astimezone(tz).date().isoformat()
        except Exception:
            day = call.started_at.date().isoformat()
        self._keys[(call.borrower_id, day)].append((call.started_at, call.call_id))

    def findings(self) -> dict[str, Finding]:
        """call_id -> finding for every call beyond the daily cap (sorted by time, then id)."""
        out: dict[str, Finding] = {}
        if not self.enabled:
            return out
        sev = self.policy.severity("call_frequency")
        for (borrower, day), items in self._keys.items():
            if len(items) <= self.cap:
                continue
            ordered = sorted(items, key=lambda x: (x[0], x[1]))
            for n, (_, cid) in enumerate(ordered[self.cap:], start=self.cap + 1):
                out[cid] = Finding(
                    rule_id="call_frequency", severity=sev, status=FindingStatus.VIOLATION,
                    detail=f"call #{n} to borrower {borrower} on {day} (cap {self.cap}/day)",
                )
        return out
