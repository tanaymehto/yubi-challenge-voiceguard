"""Evaluation against generator ground truth (labels file is never read by the auditor).

Call level : per-rule precision / recall / F1, decision confusion matrix,
             critical-miss rate (expected violation -> predicted OK).
Turn level : classifier precision / recall at the policy thresholds,
             calibration (reliability bins + ECE), and the review-budget curve.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .classifier import LABELS, SemanticClassifier
from .models import Decision, FindingStatus, Verdict


def load_labels(path: Path) -> dict[str, dict]:
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                out[d["call_id"]] = d
    return out


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = (2 * p * r / (p + r)) if p and r else (0.0 if p is not None and r is not None else None)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": None if p is None else round(p, 4),
            "recall": None if r is None else round(r, 4),
            "f1": None if f is None else round(f, 4)}


def call_level(verdicts: Iterable[Verdict], labels: dict[str, dict]) -> dict:
    per_rule = defaultdict(lambda: [0, 0, 0])
    confusion: Counter = Counter()
    critical_miss = n_expected_violation = 0
    review_caught = 0
    for v in verdicts:
        lab = labels.get(v.call_id.split("#")[0])
        if lab is None:
            continue
        pred = {f.rule_id for f in v.findings if f.status == FindingStatus.VIOLATION}
        exp = set(lab["expected_violations"])
        for rid in pred | exp:
            if rid in pred and rid in exp:
                per_rule[rid][0] += 1
            elif rid in pred:
                per_rule[rid][1] += 1
            else:
                per_rule[rid][2] += 1
        confusion[(lab["expected_decision"], v.decision.value)] += 1
        if exp:
            n_expected_violation += 1
            if v.decision == Decision.OK:
                critical_miss += 1
            elif v.decision == Decision.NEEDS_REVIEW:
                review_caught += 1
    total = sum(confusion.values())
    correct = sum(n for (e, p), n in confusion.items() if e == p)
    return {
        "calls_scored": total,
        "decision_accuracy": round(correct / total, 4) if total else None,
        "violating_calls": n_expected_violation,
        "missed_violation_rate": round(critical_miss / n_expected_violation, 4) if n_expected_violation else None,
        "violations_routed_to_review": review_caught,
        "confusion": {f"{e}->{p}": n for (e, p), n in sorted(confusion.items())},
        "per_rule": {rid: _prf(*vals) for rid, vals in sorted(per_rule.items())},
    }


def turn_level(clf: SemanticClassifier, rows: list[tuple[str, str, str]], thresholds: dict[str, tuple[float, float]]) -> dict:
    ctx = [r[0] for r in rows]
    txt = [r[1] for r in rows]
    y = np.array([r[2] for r in rows])
    P = clf.predict_batch(ctx, txt)
    out: dict = {"n_lines": len(rows), "labels": {}}
    for li, label in enumerate(LABELS):
        low, high = thresholds[label]
        s = P[:, li]
        t = (y == label)
        auto_v = s >= high
        grey = (s >= low) & (s < high)
        out["labels"][label] = {
            "auto_violation": _prf(int((auto_v & t).sum()), int((auto_v & ~t).sum()), int((~auto_v & t).sum())),
            # "caught" = auto-flagged OR sent to human review
            "caught_incl_review": _prf(int(((auto_v | grey) & t).sum()), int(((auto_v | grey) & ~t).sum()), int((~(auto_v | grey) & t).sum())),
            "grey_zone_rate": round(float(grey.mean()), 4),
            "calibration": calibration(s, t),
        }
    # review-budget curve: lower threshold sweep across all labels jointly
    curve = []
    any_pos = np.isin(y, LABELS)
    smax = P.max(axis=1)
    for low in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.75):
        high = max(low, 0.75)
        flagged_auto = smax >= high
        grey = (smax >= low) & (smax < high)
        missed = any_pos & ~(flagged_auto | grey)
        curve.append({"low_threshold": low, "review_rate": round(float(grey.mean()), 4),
                      "miss_rate": round(float(missed.sum() / max(1, any_pos.sum())), 4)})
    out["review_budget_curve"] = curve
    return out


def calibration(scores: np.ndarray, truth: np.ndarray, bins: int = 10) -> dict:
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for i in range(bins):
        m = (scores >= edges[i]) & (scores < edges[i + 1] if i < bins - 1 else scores <= edges[i + 1])
        if m.sum() == 0:
            continue
        conf = float(scores[m].mean())
        acc = float(truth[m].mean())
        ece += (m.sum() / len(scores)) * abs(conf - acc)
        rows.append({"bin": f"{edges[i]:.1f}-{edges[i + 1]:.1f}", "n": int(m.sum()), "mean_score": round(conf, 3), "observed_rate": round(acc, 3)})
    return {"ece": round(float(ece), 4), "bins": rows}


def thresholds_from_policy(model_cfg: dict) -> dict[str, tuple[float, float]]:
    return {l: (float(c["low"]), float(c["high"])) for l, c in model_cfg.get("labels", {}).items()}


def render_markdown(summary: dict, call_eval: Optional[dict], turn_in: Optional[dict], turn_out: Optional[dict], extra: dict) -> str:
    L = ["# VoiceGuard run report", ""]
    L += ["## Run", "", "| metric | value |", "|---|---|"]
    for k in ("input_records", "audited_calls", "exact_duplicates", "rejected_records", "accounted_for", "review_rate", "wall_seconds", "calls_per_second", "policy_version", "model_version", "cpu_count"):
        L.append(f"| {k} | {summary.get(k)} |")
    L.append(f"| decisions | {summary.get('decisions')} |")
    lat = summary.get("latency_ms_per_call", {})
    L.append(f"| latency ms/call p50 / p95 / p99 | {lat.get('p50')} / {lat.get('p95')} / {lat.get('p99')} |")
    for k, v in extra.items():
        L.append(f"| {k} | {v} |")
    if call_eval:
        L += ["", "## Call-level accuracy (out-of-sample test families)", "",
              f"- decision accuracy: **{call_eval['decision_accuracy']}**",
              f"- violating calls auto-passed as OK (missed): **{call_eval['missed_violation_rate']}**",
              f"- violating calls routed to human review instead of auto-flagged: {call_eval['violations_routed_to_review']}",
              "", "| rule | precision | recall | F1 | tp | fp | fn |", "|---|---|---|---|---|---|---|"]
        for rid, m in call_eval["per_rule"].items():
            L.append(f"| {rid} | {m['precision']} | {m['recall']} | {m['f1']} | {m['tp']} | {m['fp']} | {m['fn']} |")
        L += ["", "Decision confusion (expected->predicted): " + ", ".join(f"{k}: {v}" for k, v in call_eval["confusion"].items())]
    for title, te in (("in-distribution (train families, new seed)", turn_in), ("OUT-OF-SAMPLE (unseen test families)", turn_out)):
        if not te:
            continue
        L += ["", f"## Classifier, turn level: {title}", "", f"lines: {te['n_lines']}", "",
              "| label | auto P | auto R | caught incl. review R | grey-zone rate | ECE |", "|---|---|---|---|---|---|"]
        for label, m in te["labels"].items():
            L.append(f"| {label} | {m['auto_violation']['precision']} | {m['auto_violation']['recall']} | "
                     f"{m['caught_incl_review']['recall']} | {m['grey_zone_rate']} | {m['calibration']['ece']} |")
        L += ["", "Review budget (lower threshold vs human-review rate vs miss rate):", "", "| low thr | review rate | miss rate |", "|---|---|---|"]
        for row in te["review_budget_curve"]:
            L.append(f"| {row['low_threshold']} | {row['review_rate']} | {row['miss_rate']} |")
    return "\n".join(L) + "\n"
