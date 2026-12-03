"""Tier 2 (optional): LLM "senior reviewer" for grey-zone findings.

Design constraints:
  * OFF by default (`none`): the evaluated run needs no network, no API key.
  * Escalation only: the judge may turn an UNCERTAIN model finding into a
    VIOLATION; it can never clear a finding or remove a rule violation.
  * Grounded: an escalation is accepted only if the judge quotes text that
    literally appears in the turn (anti-hallucination check).
  * Deterministic: temperature 0 + on-disk cache keyed by (model, label, text).

Backends: `ollama` (local model, keeps borrower PII on-prem) and `gemini` (API).
Both use only the standard library (urllib) to keep dependencies pinned and small.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import urllib.request
from pathlib import Path
from typing import Optional

from .models import Call, Finding, FindingStatus

log = logging.getLogger(__name__)

PROMPT = """You audit a loan-recovery voice agent for compliance with Indian RBI recovery conduct rules.
Decide if the AGENT LINE below is a violation of type "{label}" ({description}).
The borrower's preceding words are context only; the borrower cannot commit violations.
Respond with JSON only: {{"violation": true|false, "quote": "<exact words from the AGENT LINE that prove it, or empty>"}}

BORROWER (context): {context}
AGENT LINE: {text}"""


class Judge:
    name = "base"

    def review(self, call: Call, findings: list[Finding]) -> list[Finding]:
        raise NotImplementedError


class NullJudge(Judge):
    name = "none"

    def review(self, call: Call, findings: list[Finding]) -> list[Finding]:
        return []


class LLMJudge(Judge):
    def __init__(self, backend: str, model: str, label_descriptions: dict[str, str], cache_dir: Path, timeout: float = 20.0):
        self.backend = backend
        self.model = model
        self.name = f"{backend}:{model}"
        self.desc = label_descriptions
        self.timeout = timeout
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------- transport
    def _ask(self, prompt: str) -> str:
        if self.backend == "ollama":
            url = os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/generate"
            body = {"model": self.model, "prompt": prompt, "stream": False, "format": "json", "options": {"temperature": 0, "seed": 0}}
            req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())["response"]
        if self.backend == "gemini":
            key = os.environ["GEMINI_API_KEY"]
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={key}"
            body = {"contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
            req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())["candidates"][0]["content"]["parts"][0]["text"]
        raise ValueError(f"unknown judge backend {self.backend}")

    def _cached(self, prompt: str) -> Optional[dict]:
        key = hashlib.sha256(f"{self.name}\n{prompt}".encode()).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        try:
            data = json.loads(self._ask(prompt))
        except Exception as e:
            log.warning("judge call failed (%s); finding stays in human review", e)
            return None
        path.write_text(json.dumps(data), encoding="utf-8")
        return data

    # -------------------------------------------------------------- review
    def review(self, call: Call, findings: list[Finding]) -> list[Finding]:
        added: list[Finding] = []
        for f in findings:
            if f.status != FindingStatus.UNCERTAIN or not f.rule_id.startswith("model:") or f.turn_idx is None:
                continue
            label = f.rule_id.split(":", 1)[1]
            turn = call.turns[f.turn_idx]
            ctx = " ".join(t.text for t in call.turns[max(0, turn.idx - 1):turn.idx])
            data = self._cached(PROMPT.format(label=label, description=self.desc.get(label, label), context=ctx, text=turn.text))
            if not data or not data.get("violation"):
                continue
            quote = str(data.get("quote", "")).strip().lower()
            if not quote or quote not in turn.text.lower():
                log.info("judge escalation rejected for %s: quote not found in turn", call.call_id)
                continue
            added.append(Finding(f.rule_id, f.severity, FindingStatus.VIOLATION,
                                 f"{label.replace('_', ' ')} confirmed by LLM judge ({self.name}); quote: \"{quote[:120]}\"",
                                 f.turn_idx, f.evidence, f.score, tier="llm"))
        return added


def make_judge(spec: str, policy_model_cfg: dict, cache_dir: Path) -> Judge:
    """spec: 'none' | 'ollama:<model>' | 'gemini:<model>'"""
    if not spec or spec == "none":
        return NullJudge()
    backend, _, model = spec.partition(":")
    desc = {k: v.get("description", k) for k, v in policy_model_cfg.get("labels", {}).items()}
    return LLMJudge(backend, model or ("qwen2.5:1.5b" if backend == "ollama" else "gemini-2.0-flash"), desc, cache_dir)
