"""Human-in-the-loop retraining (active learning).

Reviewer decisions from every finished run are turned into training rows:

  * confirmed_violation on a model finding  -> (context, turn text, <label>)
  * false_alarm on a model finding          -> (context, turn text, "clean")
  * escalate                                -> ignored (no ground truth given)
  * decisions on RULE findings              -> not training data; reported as
    policy feedback (a false alarm there means a cue list needs editing)

The human rows are added to the synthetic train-family rows and given their
own calibration group, so calibration still measures out-of-family behaviour.
Each human row is repeated `weight` times: one reviewer label is worth more
than one template paraphrase. The new model gets a new version stamp, and
every verdict records which version produced it.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Optional

from .adapters import AdapterConfig, iter_records
from .classifier import SemanticClassifier
from .datagen.generator import training_lines
from .models import Call, Speaker
from .policy import Policy


def collect(runs_dir: Path) -> tuple[list[tuple[str, str, str, str]], dict]:
    rows: list[tuple[str, str, str, str]] = []
    stats: Counter = Counter()
    policy_feedback: list[dict] = []
    for run in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        dec_path = run / "out" / "review_decisions.jsonl"
        if not dec_path.exists():
            continue
        decisions: dict[str, dict] = {}
        for line in dec_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                decisions[d["call_id"]] = d  # last decision per call wins
        verdicts = {}
        with (run / "out" / "verdicts.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                v = json.loads(line)
                if v["call_id"] in decisions:
                    verdicts[v["call_id"]] = v
        mapping = run / "mapping.yaml"
        calls = {c.call_id: c for c in iter_records(run / "input", AdapterConfig.load(str(mapping) if mapping.exists() else None))
                 if isinstance(c, Call) and c.call_id in decisions}
        for cid, d in decisions.items():
            stats[d["label"]] += 1
            if d["label"] == "escalate":
                continue
            v, call = verdicts.get(cid), calls.get(cid.split("#")[0])
            if v is None or call is None:
                stats["skipped_missing_data"] += 1
                continue
            for f in v["findings"]:
                if f["turn_idx"] is None or f["turn_idx"] >= len(call.turns):
                    continue
                if not f["rule_id"].startswith("model:"):
                    if d["label"] == "false_alarm":
                        policy_feedback.append({"run": run.name, "call_id": cid, "rule_id": f["rule_id"], "detail": f["detail"]})
                    continue
                turn = call.turns[f["turn_idx"]]
                ctx = " ".join(t.text for t in call.turns[max(0, turn.idx - 1):turn.idx] if t.speaker == Speaker.CUSTOMER)
                label = f["rule_id"].split(":", 1)[1] if d["label"] == "confirmed_violation" else "clean"
                rows.append((ctx, turn.text, label, "human"))
                stats[f"rows_{label}"] += 1
    return rows, {"decisions": dict(stats), "policy_feedback": policy_feedback}


def retrain(runs_dir: Path, model_out: Path, policy_path: Optional[str] = None, weight: int = 5,
            lines_per_label: int = 600, encoder: str = "tfidf") -> dict:
    human, report = collect(runs_dir)
    base = training_lines(n_per_label=lines_per_label, seed=101, split="train")
    rows = base + human * weight
    clf = SemanticClassifier(encoder=encoder, model_cfg=Policy.load(policy_path).model).fit(rows)
    clf.save(model_out)
    report.update({"human_rows": len(human), "weight": weight, "total_rows": len(rows), "model_version": clf.version,
                   "model_path": str(model_out)})
    return report
