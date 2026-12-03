"""Canonical data model.

Every input format is converted into these types by the adapter layer; nothing
downstream ever sees raw vendor data. Plain dataclasses (no pydantic) keep the
hot path cheap and the dependency surface small.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional


class Speaker(str, Enum):
    AGENT = "agent"
    CUSTOMER = "customer"
    UNKNOWN = "unknown"


class Severity(int, Enum):
    INFO = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class FindingStatus(str, Enum):
    VIOLATION = "violation"        # rule definitely broken
    UNVERIFIABLE = "unverifiable"  # data needed to check the rule is missing
    UNCERTAIN = "uncertain"        # model score in the grey zone
    ERROR = "error"                # detector crashed / timed out


class Decision(str, Enum):
    OK = "OK"
    VIOLATION = "VIOLATION"
    NEEDS_REVIEW = "NEEDS_REVIEW"


@dataclass(frozen=True)
class Turn:
    idx: int
    speaker: Speaker
    text: str
    start: Optional[float] = None          # seconds from call start
    end: Optional[float] = None
    asr_confidence: Optional[float] = None  # 0..1 if the transcript came from ASR


@dataclass(frozen=True)
class Call:
    call_id: str
    turns: tuple[Turn, ...]
    started_at: Optional[datetime] = None   # timezone-aware when known
    borrower_tz: Optional[str] = None
    borrower_id: Optional[str] = None
    lender_name: Optional[str] = None
    direction: Optional[str] = None         # "outbound" | "inbound"
    consent_off_hours: Optional[bool] = None
    language: Optional[str] = None
    content_hash: str = ""
    source: str = ""                         # file:line for traceability

    def agent_turns(self) -> list[Turn]:
        """Agent turns. UNKNOWN speakers are included (conservative: anything we
        cannot attribute is audited as if the agent said it)."""
        return [t for t in self.turns if t.speaker != Speaker.CUSTOMER]


def compute_content_hash(call_id: str, turns: tuple[Turn, ...], started_at: Optional[datetime]) -> str:
    """Stable hash of the semantically meaningful payload (used for dedup)."""
    payload = {
        "id": call_id,
        "t": [[t.speaker.value, t.text, t.start, t.end] for t in turns],
        "s": started_at.isoformat() if started_at else None,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class Finding:
    rule_id: str
    severity: Severity
    status: FindingStatus
    detail: str
    turn_idx: Optional[int] = None
    evidence: Optional[str] = None
    score: Optional[float] = None
    tier: str = "rules"  # rules | model | llm | system

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.name
        d["status"] = self.status.value
        return d


@dataclass
class Verdict:
    call_id: str
    decision: Decision
    max_severity: Severity
    findings: list[Finding] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    review_priority: float = 0.0
    policy_version: str = ""
    model_version: str = ""
    source: str = ""
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "decision": self.decision.value,
            "max_severity": self.max_severity.name,
            "review_priority": round(self.review_priority, 4),
            "review_reasons": self.review_reasons,
            "findings": [f.to_dict() for f in self.findings],
            "policy_version": self.policy_version,
            "model_version": self.model_version,
            "source": self.source,
            "latency_ms": round(self.latency_ms, 3),
        }


@dataclass
class RejectedRecord:
    source: str
    reason: str
    raw_preview: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
