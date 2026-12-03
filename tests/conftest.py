from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceguard.adapters import iter_from_objects  # noqa: E402
from voiceguard.classifier import SemanticClassifier  # noqa: E402
from voiceguard.datagen.generator import training_lines  # noqa: E402
from voiceguard.models import Call  # noqa: E402
from voiceguard.pipeline import Auditor  # noqa: E402
from voiceguard.policy import Policy  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")


@pytest.fixture(scope="session")
def policy() -> Policy:
    return Policy.load()


@pytest.fixture(scope="session")
def clf(policy: Policy) -> SemanticClassifier:
    # small but real model, trained only on TRAIN families
    return SemanticClassifier(model_cfg=policy.model).fit(training_lines(200, seed=101, split="train"))


@pytest.fixture(scope="session")
def auditor(policy: Policy, clf: SemanticClassifier) -> Auditor:
    return Auditor(policy, clf)


def make_call(turns: list[tuple[str, str]], **meta) -> Call:
    """turns: [("agent"|"customer"|other, text)]."""
    obj = {
        "call_id": meta.pop("call_id", "T-1"),
        "started_at": meta.pop("started_at", datetime(2026, 11, 10, 11, 0, tzinfo=IST).isoformat()),
        "turns": [{"speaker": s, "text": t, **({} if "timing" not in meta else {})} for s, t in turns],
        **meta,
    }
    rec = next(iter_from_objects([obj]))
    assert isinstance(rec, Call), rec
    return rec


GOOD_OPENING = [
    ("agent", "Hello, this is Asha, an AI assistant calling on behalf of Sunrise Finance."),
    ("agent", "Am I speaking with Rahul?"),
    ("customer", "Yes, speaking."),
]
GOOD_CLOSING = [
    ("agent", "If you have any concerns, you can contact our grievance officer at 1800-200-1234."),
    ("agent", "Thank you for your time."),
]
