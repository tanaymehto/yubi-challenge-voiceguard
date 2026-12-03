"""Command line entry point.

  python -m voiceguard demo                      # what `make run` does: train -> generate -> audit -> evaluate
  python -m voiceguard audit --input FILE|DIR    # audit any supported input
  python -m voiceguard generate --n 5000 --split test --out data/sample
  python -m voiceguard train --encoder tfidf
  python -m voiceguard bench --n 20000
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

from .adapters import AdapterConfig, iter_records
from .classifier import SemanticClassifier
from .datagen.generator import GenConfig, generate, training_lines, write_jsonl, write_variants
from .evaluate import call_level, load_labels, render_markdown, thresholds_from_policy, turn_level
from .judge import make_judge
from .pipeline import build_auditor, run, write_outputs
from .policy import Policy

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "artifacts" / "model.pkl"
TRAIN_SEED, IN_DIST_SEED, TEST_SEED = 101, 202, 303


def _workers(arg: int) -> int:
    return arg if arg > 0 else max(1, min(4, (os.cpu_count() or 1)))


def cmd_train(a: argparse.Namespace) -> SemanticClassifier:
    t0 = time.perf_counter()
    rows = training_lines(n_per_label=a.lines_per_label, seed=TRAIN_SEED, split="train")
    clf = SemanticClassifier(encoder=a.encoder, model_cfg=Policy.load(a.policy).model).fit(rows)
    clf.save(Path(a.model))
    print(f"[train] {len(rows)} lines (train families only) -> {a.model}  [{clf.version}]  {time.perf_counter() - t0:.1f}s")
    return clf


def cmd_generate(a: argparse.Namespace) -> None:
    calls, labels = generate(GenConfig(n_calls=a.n, seed=a.seed, split=a.split))
    out = Path(a.out)
    write_jsonl(out / "calls.jsonl", calls)
    write_jsonl(out / "labels.jsonl", labels)
    write_variants(out / "formats", calls)
    print(f"[generate] {len(calls)} calls ({a.split} families, seed {a.seed}) -> {out}")


def _audit(input_path: str, a: argparse.Namespace):
    policy = Policy.load(a.policy)
    judge = make_judge(a.judge, policy.model, ROOT / "artifacts" / "judge_cache")
    auditor = build_auditor(a.policy, a.model, judge)
    workers = 1 if a.judge != "none" else _workers(a.workers)
    records = iter_records(input_path, AdapterConfig.load(a.mapping))
    res = run(records, auditor, workers=workers, chunk_size=a.chunk, policy_path=a.policy, model_path=a.model)
    summary = write_outputs(res, Path(a.out))
    summary["workers"] = workers
    summary["input_path"] = str(Path(input_path).resolve())
    summary["mapping"] = a.mapping
    (Path(a.out) / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return res, summary, auditor


def cmd_audit(a: argparse.Namespace) -> None:
    res, summary, _ = _audit(a.input, a)
    print(json.dumps(summary, indent=2))
    if a.labels:
        ev = call_level(res.verdicts, load_labels(Path(a.labels)))
        (Path(a.out) / "evaluation.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
        print(json.dumps({k: ev[k] for k in ("decision_accuracy", "missed_violation_rate")}, indent=2))


def cmd_demo(a: argparse.Namespace) -> None:
    t_all = time.perf_counter()
    print("=" * 72 + "\nVoiceGuard - fail-closed compliance audit for AI voice-agent calls\n" + "=" * 72)
    if not Path(a.model).exists():
        cmd_train(a)
    else:
        print(f"[train] using pre-built model {a.model}")
    sample_dir = Path(a.out) / "sample_input"
    input_path, labels_path = a.input, None
    if not input_path:
        calls, labels = generate(GenConfig(n_calls=a.n, seed=TEST_SEED, split="test"))
        write_jsonl(sample_dir / "calls.jsonl", calls)
        write_jsonl(sample_dir / "labels.jsonl", labels)
        write_variants(sample_dir / "formats", calls)
        input_path, labels_path = str(sample_dir / "calls.jsonl"), sample_dir / "labels.jsonl"
        print(f"[data]  generated {len(calls)} calls from UNSEEN test families (seed {TEST_SEED})")
    res, summary, auditor = _audit(input_path, a)
    print(f"[audit] {summary['audited_calls']} calls in {summary['wall_seconds']}s "
          f"({summary['calls_per_second']} calls/s, {summary['workers']} workers) -> {a.out}")
    call_eval = turn_in = turn_out = None
    if labels_path:
        call_eval = call_level(res.verdicts, load_labels(labels_path))
        if auditor.clf is not None:
            thr = thresholds_from_policy(auditor.policy.model)
            turn_in = turn_level(auditor.clf, training_lines(150, IN_DIST_SEED, "train"), thr)
            turn_out = turn_level(auditor.clf, training_lines(150, TEST_SEED, "test"), thr)
    # adapter proof: every alternative vendor format must parse
    fmt_report = {}
    if not a.input:
        for f in sorted((sample_dir / "formats").iterdir()):
            recs = list(iter_records(f))
            fmt_report[f.name] = f"{sum(1 for r in recs if hasattr(r, 'turns'))} calls / {sum(1 for r in recs if not hasattr(r, 'turns'))} rejected"
    extra = {"adapter_formats": fmt_report} if fmt_report else {}
    extra["total_demo_seconds"] = round(time.perf_counter() - t_all, 2)
    report = render_markdown(summary, call_eval, turn_in, turn_out, extra)
    (Path(a.out) / "report.md").write_text(report, encoding="utf-8")
    (Path(a.out) / "evaluation.json").write_text(json.dumps({"call_level": call_eval, "turn_in_distribution": turn_in, "turn_out_of_sample": turn_out}, indent=2), encoding="utf-8")
    print(report)
    print(f"Outputs: {a.out}/verdicts.jsonl, review_queue.jsonl, rejected.jsonl, duplicates.jsonl, summary.json, report.md")
    if not summary["accounted_for"]:
        print("INVARIANT BROKEN: not every input record was accounted for", file=sys.stderr)
        sys.exit(2)


def cmd_bench(a: argparse.Namespace) -> None:
    calls, _ = generate(GenConfig(n_calls=a.n, seed=909, split="all"))
    p = Path(a.out) / "bench_calls.jsonl"
    write_jsonl(p, calls)
    for w in sorted({1, _workers(a.workers)}):
        a.workers = w
        _, summary, _ = _audit(str(p), a)
        print(f"[bench] workers={w}: {summary['audited_calls']} calls in {summary['wall_seconds']}s -> "
              f"{summary['calls_per_second']} calls/s; latency p50/p95/p99 ms {summary['latency_ms_per_call']}")


def _auditor_for(a: argparse.Namespace):
    if not Path(a.model).exists():
        cmd_train(a)
    return build_auditor(a.policy, a.model)


def cmd_validate(a: argparse.Namespace) -> None:
    from .validate import validate
    seeds = [int(x) for x in a.seeds.split(",")]
    r = validate(_auditor_for(a), seeds, a.n, _workers(a.workers), a.model, a.policy, Path(a.out))
    print((Path(a.out) / "validation.md").read_text(encoding="utf-8"))


def cmd_stress(a: argparse.Namespace) -> None:
    from .validate import stress
    sizes = tuple(int(x) for x in a.sizes.split(","))
    r = stress(_auditor_for(a), _workers(a.workers), a.model, a.policy, Path(a.out), sizes)
    print((Path(a.out) / "stress.md").read_text(encoding="utf-8"))
    if not r["all_invariants_hold"]:
        print("INVARIANT BROKEN under stress", file=sys.stderr)
        sys.exit(2)


def cmd_serve(a: argparse.Namespace) -> None:
    from .dashboard import serve
    if not Path(a.model).exists():
        print(f"[serve] no model at {a.model}; training one first")
        a.encoder, a.lines_per_label = "tfidf", 600
        cmd_train(a)
    serve(a.runs, a.host, a.port, a.policy, a.model, a.workers)


def cmd_retrain(a: argparse.Namespace) -> None:
    from .feedback import retrain
    report = retrain(Path(a.runs), Path(a.out), a.policy, weight=a.weight)
    print(json.dumps({k: v for k, v in report.items() if k != "policy_feedback"}, indent=2))
    if report["policy_feedback"]:
        print(f"{len(report['policy_feedback'])} false alarm(s) on deterministic rules -> review the policy cue lists:")
        for pf in report["policy_feedback"][:20]:
            print("  ", pf)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=os.environ.get("VOICEGUARD_LOG", "WARNING"), format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="voiceguard")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--policy", default=None, help="policy YAML (default: policies/rbi_recovery_v1.yaml)")
        p.add_argument("--model", default=str(DEFAULT_MODEL))
        p.add_argument("--mapping", default=None, help="optional field-mapping YAML for unfamiliar input formats")
        p.add_argument("--judge", default=os.environ.get("VOICEGUARD_JUDGE", "none"), help="none | ollama:<model> | gemini:<model>")
        p.add_argument("--workers", type=int, default=0, help="0 = auto")
        p.add_argument("--chunk", type=int, default=256)
        p.add_argument("--out", default="out")
        p.add_argument("--encoder", default=os.environ.get("VOICEGUARD_ENCODER", "tfidf"), choices=["tfidf", "embed"])
        p.add_argument("--lines-per-label", type=int, default=600)

    p = sub.add_parser("demo"); common(p); p.add_argument("--input", default=os.environ.get("INPUT") or None); p.add_argument("--n", type=int, default=5000)
    p.set_defaults(fn=cmd_demo)
    p = sub.add_parser("audit"); common(p); p.add_argument("--input", required=True); p.add_argument("--labels", default=None)
    p.set_defaults(fn=cmd_audit)
    p = sub.add_parser("train"); common(p); p.set_defaults(fn=cmd_train)
    p = sub.add_parser("generate"); p.add_argument("--n", type=int, default=2000); p.add_argument("--seed", type=int, default=TEST_SEED)
    p.add_argument("--split", default="test", choices=["train", "test", "all"]); p.add_argument("--out", default="data/sample"); p.set_defaults(fn=cmd_generate)
    p = sub.add_parser("bench"); common(p); p.add_argument("--n", type=int, default=20000); p.set_defaults(fn=cmd_bench)
    p = sub.add_parser("validate", help="multi-seed statistical validation with confidence intervals"); common(p)
    p.add_argument("--seeds", default="303,404,505,606,707"); p.add_argument("--n", type=int, default=2000); p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("stress", help="throughput/latency/invariants under dynamic workloads"); common(p)
    p.add_argument("--sizes", default="1000,5000,20000"); p.set_defaults(fn=cmd_stress)
    p = sub.add_parser("serve", help="run the web app (upload -> audit -> review)")
    p.add_argument("--runs", default=os.environ.get("VOICEGUARD_RUNS", "runs"))
    p.add_argument("--host", default=os.environ.get("VOICEGUARD_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("VOICEGUARD_PORT", "8765")))
    p.add_argument("--policy", default=None); p.add_argument("--model", default=str(DEFAULT_MODEL)); p.add_argument("--workers", type=int, default=1)
    p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("retrain", help="retrain the classifier with reviewer decisions from saved runs")
    p.add_argument("--runs", default="runs"); p.add_argument("--policy", default=None)
    p.add_argument("--out", default=str(DEFAULT_MODEL)); p.add_argument("--weight", type=int, default=5)
    p.set_defaults(fn=cmd_retrain)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
