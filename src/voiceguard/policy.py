"""Policy loading. A policy is versioned YAML; every verdict is stamped with
its version so an auditor can reproduce any past decision."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .models import Severity

DEFAULT_POLICY = Path(__file__).resolve().parents[2] / "policies" / "rbi_recovery_v1.yaml"


@dataclass
class Policy:
    version: str
    default_timezone: str
    rules: dict[str, dict[str, Any]]
    model: dict[str, Any]
    fingerprint: str  # sha256 of the YAML -> detects silent edits under the same version

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Policy":
        p = Path(path) if path else DEFAULT_POLICY
        raw = p.read_bytes()
        data = yaml.safe_load(raw)
        policy = cls(
            version=str(data["version"]),
            default_timezone=data.get("default_timezone", "Asia/Kolkata"),
            rules=data.get("rules", {}),
            model=data.get("model", {}),
            fingerprint=hashlib.sha256(raw).hexdigest()[:12],
        )
        policy.validate()
        return policy

    @property
    def stamp(self) -> str:
        return f"{self.version}@{self.fingerprint}"

    def enabled(self, rule_id: str) -> bool:
        return bool(self.rules.get(rule_id, {}).get("enabled", False))

    def severity(self, rule_id: str, key: str = "severity") -> Severity:
        return Severity[str(self.rules[rule_id][key]).upper()]

    def validate(self) -> None:
        """Fail fast on a malformed policy: bad regex or severity must never reach production."""
        for rid, cfg in self.rules.items():
            for k, v in cfg.items():
                if k.endswith("cues"):
                    for pat in v:
                        re.compile(pat)
                if k.startswith("severity"):
                    Severity[str(v).upper()]
        for label, cfg in self.model.get("labels", {}).items():
            Severity[str(cfg["severity"]).upper()]
            if not (0.0 <= cfg["low"] <= cfg["high"] <= 1.0):
                raise ValueError(f"model label {label}: need 0 <= low <= high <= 1")


_CACHE: dict[tuple[str, int], re.Pattern[str]] = {}


def cue_regex(patterns: list[str]) -> re.Pattern[str]:
    """Compile a list of cue patterns into one alternation (cached)."""
    key = ("\u0000".join(patterns), 0)
    if key not in _CACHE:
        _CACHE[key] = re.compile("|".join(f"(?:{p})" for p in patterns))
    return _CACHE[key]
