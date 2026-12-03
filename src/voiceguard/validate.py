"""Statistical validation and stress testing.

  voiceguard validate   accuracy metrics across independent seeds:
                        mean ± sd, t-based 95% CI over seeds, bootstrap 95% CI
                        over pooled calls, plus a reliability diagram (SVG)
  voiceguard stress     throughput / latency / memory under dynamic workloads,
                        with the core invariants re-checked in every scenario
"""
from __future__ import annotations

import json
import math
import os
import random
import resource
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .adapters import iter_from_objects
from .classifier import LABELS
from .datagen.corrupt import corrupt
from .datagen.generator import GenConfig, generate, training_lines
from .evaluate import calibration, call_level, thresholds_from_policy, turn_level
from .models import Decision, FindingStatus
from .pipeline import Auditor, run

T_975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}


def _ci_over_seeds(xs: list[float]) -> dict:
    a = np.array(xs, dtype=float)
    n = len(a)
    mean, sd = float(a.mean()), float(a.std(ddof=1)) if n > 1 else 0.0
    half = T_975.get(n, 1.96) * sd / math.sqrt(n) if n > 1 else 0.0
    return {"mean": round(mean, 4), "sd": round(sd, 4), "ci95": [round(mean - half, 4), round(mean + half, 4)],
            "min": round(float(a.min()), 4), "max": round(float(a.max()), 4), "n_seeds": n}


def _bootstrap(outcomes: np.ndarray, iters: int = 2000, seed: int = 0) -> list[float]:
    """Percentile bootstrap CI of a mean over per-call 0/1 outcomes."""
    if len(outcomes) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(outcomes), size=(iters, len(outcomes)))
    means = outcomes[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


# ======================================================================= validate
def validate(auditor: Auditor, seeds: list[int], n_calls: int, workers: int, model_path: Optional[str],
             policy_path: Optional[str], out_dir: Path, log: Callable[[str], None] = print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed: list[dict] = []
    correct_all, missed_all = [], []
    pooled_scores, pooled_truth = [], []
    thr = thresholds_from_policy(auditor.policy.model)
    for s in seeds:
        t0 = time.perf_counter()
        calls, labels = generate(GenConfig(n_calls=n_calls, seed=s, split="test"))
        res = run(iter_from_objects(calls), auditor, workers=workers, model_path=model_path, policy_path=policy_path)
        lab = {l["call_id"]: l for l in labels}
        ev = call_level(res.verdicts, lab)
        for v in res.verdicts:
            l = lab[v.call_id.split("#")[0]]
            correct_all.append(1.0 if l["expected_decision"] == v.decision.value else 0.0)
            if l["expected_violations"]:
                missed_all.append(1.0 if v.decision == Decision.OK else 0.0)
        rows = training_lines(150, s, "test")
        tl = turn_level(auditor.clf, rows, thr) if auditor.clf else None
        if auditor.clf:
            P = auditor.clf.predict_batch([r[0] for r in rows], [r[1] for r in rows])
            pooled_scores.append(P)
            pooled_truth.extend(r[2] for r in rows)
        review_rate = sum(1 for v in res.verdicts if v.decision == Decision.NEEDS_REVIEW) / max(1, len(res.verdicts))
        rec = {"seed": s, "calls": len(res.verdicts), "decision_accuracy": ev["decision_accuracy"],
               "missed_violation_rate": ev["missed_violation_rate"], "review_rate": round(review_rate, 4),
               "auto_decided_rate": round(1 - review_rate, 4)}
        for rule, m in ev["per_rule"].items():
            rec[f"recall:{rule}"] = m["recall"]
            rec[f"precision:{rule}"] = m["precision"]
        if tl:
            for label, m in tl["labels"].items():
                rec[f"oos_auto_recall:{label}"] = m["auto_violation"]["recall"]
                rec[f"oos_caught_recall:{label}"] = m["caught_incl_review"]["recall"]
        per_seed.append(rec)
        log(f"[validate] seed {s}: accuracy {ev['decision_accuracy']:.4f}, missed {ev['missed_violation_rate']:.4f}, "
            f"review {review_rate:.4f}  ({time.perf_counter() - t0:.1f}s)")

    keys = [k for k in per_seed[0] if k not in ("seed", "calls")]
    summary = {k: _ci_over_seeds([r[k] for r in per_seed if r.get(k) is not None]) for k in keys
               if any(r.get(k) is not None for r in per_seed)}
    boot = {"decision_accuracy": _bootstrap(np.array(correct_all)), "missed_violation_rate": _bootstrap(np.array(missed_all)),
            "n_calls_pooled": len(correct_all), "n_violating_calls_pooled": len(missed_all)}
    calib = {}
    if pooled_scores:
        P = np.vstack(pooled_scores)
        y = np.array(pooled_truth)
        calib = {label: calibration(P[:, i], y == label) for i, label in enumerate(LABELS)}
        (out_dir / "calibration.svg").write_text(reliability_svg(calib), encoding="utf-8")
    result = {"seeds": seeds, "calls_per_seed": n_calls, "per_seed": per_seed, "summary": summary,
              "bootstrap_ci95_pooled": boot, "calibration_oos": calib,
              "model_version": auditor.model_version, "policy_version": auditor.policy.stamp}
    (out_dir / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out_dir / "validation.md").write_text(validation_markdown(result), encoding="utf-8")
    return result


def validation_markdown(r: dict) -> str:
    def row(name: str, key: str, pct: bool = True) -> str:
        s = r["summary"].get(key)
        if not s:
            return ""
        f = (lambda x: f"{x * 100:.1f}%") if pct else (lambda x: f"{x:.3f}")
        return f"| {name} | {f(s['mean'])} ± {f(s['sd'])} | {f(s['ci95'][0])} – {f(s['ci95'][1])} | {f(s['min'])} – {f(s['max'])} |"
    L = [f"# Statistical validation ({len(r['seeds'])} independent seeds × {r['calls_per_seed']} calls, unseen test families)", "",
         f"model `{r['model_version']}` · policy `{r['policy_version']}`", "",
         "| metric | mean ± sd | 95% CI (t, over seeds) | range |", "|---|---|---|---|",
         row("Decision accuracy", "decision_accuracy"), row("Violating calls passed as OK", "missed_violation_rate"),
         row("Decided automatically", "auto_decided_rate"), row("Sent to human review", "review_rate")]
    for label in LABELS:
        L.append(row(f"AI {label}: auto-flag recall (OOS)", f"oos_auto_recall:{label}"))
        L.append(row(f"AI {label}: caught incl. review (OOS)", f"oos_caught_recall:{label}"))
    for rule in ("calling_hours", "identity_before_disclosure", "pii_exposure", "grievance_disclosure", "stop_request_ignored", "call_frequency"):
        L.append(row(f"Rule {rule}: recall", f"recall:{rule}"))
    b = r["bootstrap_ci95_pooled"]
    L += ["", f"Bootstrap 95% CI over {b['n_calls_pooled']:,} pooled calls (2,000 resamples): decision accuracy "
          f"{b['decision_accuracy'][0] * 100:.1f}% – {b['decision_accuracy'][1] * 100:.1f}%; violating calls passed as OK "
          f"{b['missed_violation_rate'][0] * 100:.1f}% – {b['missed_violation_rate'][1] * 100:.1f}% (n={b['n_violating_calls_pooled']:,}).",
          "", "Calibration (reliability diagram, out-of-sample): `calibration.svg`. ECE per label: " +
          ", ".join(f"{k} {v['ece']:.3f}" for k, v in r.get("calibration_oos", {}).items())]
    return "\n".join(x for x in L if x is not None) + "\n"


def reliability_svg(calib: dict) -> str:
    """Small multiples, one reliability diagram per label (single series each).
    Dot = one score bin (area ~ count); dashed diagonal = perfect calibration.
    Native <title> tooltips give exact values on hover."""
    W, H, PAD, GAP = 220, 220, 34, 24
    ink, muted, grid, accent, surface = "#1d1f24", "#6b6f78", "#e4e1d8", "#3b4cca", "#ffffff"
    total_w = len(calib) * (W + GAP) + GAP
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{H + 90}" viewBox="0 0 {total_w} {H + 90}" '
             f'font-family="Inter, Segoe UI, system-ui, sans-serif" role="img" aria-label="Reliability diagrams per label">',
             f'<rect width="100%" height="100%" fill="{surface}"/>',
             f'<text x="{GAP}" y="20" font-size="13" font-weight="600" fill="{ink}">Calibration on unseen phrasings: predicted score vs observed violation rate</text>']
    for i, (label, c) in enumerate(calib.items()):
        x0, y0 = GAP + i * (W + GAP), 60
        pw, ph = W - PAD, H - PAD
        X = lambda v: x0 + PAD + v * pw
        Y = lambda v: y0 + ph - v * ph
        parts.append(f'<text x="{x0 + PAD}" y="{y0 - 6}" font-size="12" font-weight="600" fill="{ink}">{label} · ECE {c["ece"]:.3f}</text>')
        for t in (0, .25, .5, .75, 1):
            parts.append(f'<line x1="{X(0)}" x2="{X(1)}" y1="{Y(t)}" y2="{Y(t)}" stroke="{grid}" stroke-width="1"/>')
            parts.append(f'<text x="{X(0) - 6}" y="{Y(t) + 4}" font-size="10" text-anchor="end" fill="{muted}">{t:g}</text>')
            parts.append(f'<text x="{X(t)}" y="{Y(0) + 14}" font-size="10" text-anchor="middle" fill="{muted}">{t:g}</text>')
        parts.append(f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(1)}" y2="{Y(1)}" stroke="{muted}" stroke-width="1.5" stroke-dasharray="4 4"/>')
        pts = [(b["mean_score"], b["observed_rate"], b["n"], b["bin"]) for b in c["bins"]]
        if len(pts) > 1:
            parts.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (accent, " ".join(f"{X(p[0]):.1f},{Y(p[1]):.1f}" for p in pts)))
        nmax = max((p[2] for p in pts), default=1)
        for sx, sy, n, b in pts:
            r = 4 + 6 * math.sqrt(n / nmax)
            parts.append(f'<circle cx="{X(sx):.1f}" cy="{Y(sy):.1f}" r="{r:.1f}" fill="{accent}" stroke="{surface}" stroke-width="2">'
                         f'<title>{label} bin {b}: mean score {sx:.2f}, observed rate {sy:.2f}, n={n}</title></circle>')
        if i == 0:
            parts.append(f'<text x="{X(0.5)}" y="{Y(0) + 30}" font-size="10" text-anchor="middle" fill="{muted}">predicted score</text>')
            parts.append(f'<text transform="translate({x0 + 8},{Y(0.5)}) rotate(-90)" font-size="10" text-anchor="middle" fill="{muted}">observed rate</text>')
    parts.append(f'<text x="{GAP}" y="{H + 82}" font-size="10" fill="{muted}">Dot area ∝ lines in bin. Dashed = perfect calibration. Pooled over all validation seeds.</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ======================================================================= stress
def _rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024.0 if os.uname().sysname == "Linux" else r / (1024.0 * 1024.0)


def _check_invariants(res, n_objects: int) -> dict:
    ids = [v.call_id for v in res.verdicts]
    unsafe_ok = sum(1 for v in res.verdicts if v.decision == Decision.OK and v.findings)
    review_not_ok = all(v.decision != Decision.OK for v in res.verdicts
                        if any(f.status in (FindingStatus.UNCERTAIN, FindingStatus.UNVERIFIABLE, FindingStatus.ERROR) for f in v.findings))
    return {"totality": res.n_input == n_objects == len(res.verdicts) + len(res.duplicates) + len(res.rejected),
            "unique_verdicts": len(ids) == len(set(ids)), "fail_closed": unsafe_ok == 0 and review_not_ok}


def _scenario(name: str, objs: list, auditor: Auditor, workers: int, chunk: int, model_path, policy_path) -> dict:
    t0 = time.perf_counter()
    res = run(iter_from_objects(objs), auditor, workers=workers, chunk_size=chunk, model_path=model_path, policy_path=policy_path)
    wall = time.perf_counter() - t0
    lat = np.array([v.latency_ms for v in res.verdicts]) if res.verdicts else np.array([0.0])
    inv = _check_invariants(res, len(objs))
    return {"scenario": name, "input_records": len(objs), "audited": len(res.verdicts), "rejected": len(res.rejected),
            "duplicates": len(res.duplicates), "wall_s": round(wall, 2), "calls_per_s": round(len(res.verdicts) / wall, 1),
            "p50_ms": round(float(np.percentile(lat, 50)), 2), "p95_ms": round(float(np.percentile(lat, 95)), 2),
            "p99_ms": round(float(np.percentile(lat, 99)), 2), "peak_rss_mb": round(_rss_mb(), 1),
            "workers": workers, "chunk": chunk, "invariants_hold": all(inv.values()), **{f"inv_{k}": v for k, v in inv.items()}}


def stress(auditor: Auditor, workers: int, model_path: Optional[str], policy_path: Optional[str], out_dir: Path,
           sizes: tuple[int, ...] = (1000, 5000, 20000), log: Callable[[str], None] = print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    big, _ = generate(GenConfig(n_calls=max(sizes), seed=777, split="all"))

    def add(r: dict) -> None:
        rows.append(r)
        log(f"[stress] {r['scenario']:<42} {r['calls_per_s']:>8} calls/s  p95 {r['p95_ms']:>6} ms  p99 {r['p99_ms']:>6} ms  "
            f"invariants {'OK' if r['invariants_hold'] else 'BROKEN'}")

    for n in sizes:  # 1) scale: does throughput stay flat as volume grows?
        add(_scenario(f"scale: {n:,} calls", big[:n], auditor, workers, 256, model_path, policy_path))
    rng = random.Random(1)  # 2) dirty stream: 30% damaged records
    dirty = []
    for c in big[:5000]:
        x = corrupt(c, rng, p=0.3)
        dirty.extend(x if isinstance(x, list) else [x])
    add(_scenario("dirty: 5,000 calls, 30% corrupted", dirty, auditor, workers, 256, model_path, policy_path))
    long_calls = []  # 3) long calls: 300 turns each
    for i, c in enumerate(big[:300]):
        turns = (c["turns"] * (300 // max(1, len(c["turns"])) + 1))[:300]
        long_calls.append({**c, "call_id": f"LONG-{i}", "turns": turns})
    add(_scenario("long: 300 calls x 300 turns", long_calls, auditor, workers, 32, model_path, policy_path))
    dup = big[:2500] + big[:2500]  # 4) retry storm: every call delivered twice
    add(_scenario("retry storm: 2,500 calls sent twice", dup, auditor, workers, 256, model_path, policy_path))
    add(_scenario("trickle: 2,000 calls, batch size 1", big[:2000], auditor, 1, 1, model_path, policy_path))  # 5) worst-case batching
    add(_scenario("batched: 2,000 calls, batch size 256", big[:2000], auditor, 1, 256, model_path, policy_path))
    result = {"cpu_count": os.cpu_count(), "rows": rows, "all_invariants_hold": all(r["invariants_hold"] for r in rows),
              "model_version": auditor.model_version}
    (out_dir / "stress.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    L = [f"# Stress test (cpu_count={os.cpu_count()}, workers={workers})", "",
         "| scenario | records | audited | rejected | dup | calls/s | p50 ms | p95 ms | p99 ms | peak RSS MB | invariants |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['scenario']} | {r['input_records']:,} | {r['audited']:,} | {r['rejected']} | {r['duplicates']} | {r['calls_per_s']} | "
                 f"{r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} | {r['peak_rss_mb']} | {'✅' if r['invariants_hold'] else '❌'} |")
    (out_dir / "stress.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return result
