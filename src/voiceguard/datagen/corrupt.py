"""Realistic data damage, shared by the invariant tests and the stress benchmark."""
from __future__ import annotations

import json
import random
from typing import Any

OPS = ["drop_time", "bad_time", "drop_id", "unknown_speaker", "empty_text", "garbage",
       "huge_turn", "unicode", "drop_turns", "dup"]


def corrupt(obj: dict, rng: random.Random, p: float = 0.5) -> Any:
    """Return a damaged copy of `obj` with probability p (a list means 'emit twice')."""
    if rng.random() >= p:
        return obj
    o = json.loads(json.dumps(obj))
    op = rng.choice(OPS)
    if op == "drop_time":
        o.pop("started_at", None)
    elif op == "bad_time":
        o["started_at"] = "yesterday-ish"
    elif op == "drop_id":
        o.pop("call_id", None)
    elif op == "unknown_speaker" and o["turns"]:
        rng.choice(o["turns"])["speaker"] = "spk_9"
    elif op == "empty_text" and o["turns"]:
        rng.choice(o["turns"])["text"] = ""
    elif op == "garbage":
        return rng.choice([None, 42, "string", [], {"x": 1}])
    elif op == "huge_turn" and o["turns"]:
        rng.choice(o["turns"])["text"] = "pay " * 20000
    elif op == "unicode" and o["turns"]:
        t = rng.choice(o["turns"])
        t["text"] = "​".join(t["text"]) + " \U0001f64f ₹"
    elif op == "drop_turns":
        o["turns"] = []
    elif op == "dup":
        return [o, o]
    return o
