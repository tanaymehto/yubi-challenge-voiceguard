"""VoiceGuard web service: upload call data, audit it, review the results.

    python -m voiceguard serve --runs runs --port 8765
    docker run -d --name voiceguard -p 8765:8765 -v "$PWD/runs:/app/runs" voiceguard:1.0.0 serve

A long-running server (standard library only, so the pinned dependency set is
unchanged). Policy and model are loaded ONCE at start-up. Each upload becomes a
*run* persisted under runs/<run_id>/:

    input/                 the uploaded files, untouched
    mapping.yaml           optional field mapping supplied with the upload
    meta.json              status, progress, counts
    out/                   verdicts.jsonl, review_queue.jsonl, rejected.jsonl,
                           duplicates.jsonl, summary.json, report.md
    out/review_decisions.jsonl   reviewer labels (feedback for retraining)

Audits run on a background worker so the UI stays responsive; runs survive a
restart because everything lives on the mounted volume.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import secrets
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

from .adapters import AdapterConfig, iter_records
from .models import Call
from .rules import redact

log = logging.getLogger(__name__)
WEB = Path(__file__).resolve().parent / "web"
ALLOWED_EXT = {".json", ".jsonl", ".ndjson", ".csv", ".tsv", ".txt"}
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
DOWNLOADABLE = {"verdicts.jsonl", "review_queue.jsonl", "rejected.jsonl", "duplicates.jsonl", "summary.json", "report.md", "review_decisions.jsonl", "evaluation.json"}
SEV = ["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
RUN_ID_RE = re.compile(r"^r-[0-9]{8}-[0-9]{6}-[0-9a-f]{4}$")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_name(name: str) -> str:
    base = Path(unquote(name or "")).name
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .") or "upload.jsonl"
    return base[:120]


# ===================================================================== results
class RunView:
    """Read-only view over one finished run (verdicts, transcripts, reviews)."""

    def __init__(self, run_dir: Path):
        self.dir = run_dir
        self.out = run_dir / "out"
        self.lock = threading.Lock()
        self.summary = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        self.verdicts: dict[str, dict] = {}
        with (self.out / "verdicts.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                v = json.loads(line)
                self.verdicts[v["call_id"]] = v
        mapping = run_dir / "mapping.yaml"
        self.calls: dict[str, Call] = {}
        for rec in iter_records(run_dir / "input", AdapterConfig.load(str(mapping) if mapping.exists() else None)):
            if isinstance(rec, Call):
                self.calls.setdefault(rec.call_id, rec)
        self.decisions_path = self.out / "review_decisions.jsonl"
        self.reviewed: dict[str, dict] = {}
        if self.decisions_path.exists():
            for line in self.decisions_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    self.reviewed[d["call_id"]] = d

    def summary_payload(self) -> dict:
        rules = sorted({f["rule_id"] for v in self.verdicts.values() for f in v["findings"]})
        ev = self.out / "evaluation.json"
        evaluation = json.loads(ev.read_text(encoding="utf-8")) if ev.exists() else None
        return {**self.summary, "rules": rules, "reviewed": len(self.reviewed), "evaluation": evaluation}

    def listing(self, q: dict) -> list[dict]:
        decision = q.get("decision", ["NEEDS_REVIEW"])[0]
        rule = q.get("rule", [""])[0]
        search = q.get("q", [""])[0].strip().lower()
        items = [v for v in self.verdicts.values() if decision in ("ALL", v["decision"])]
        if rule:
            items = [v for v in items if any(f["rule_id"] == rule for f in v["findings"])]
        if search:
            items = [v for v in items if search in v["call_id"].lower()]
        if decision == "NEEDS_REVIEW":
            items.sort(key=lambda v: (-v["review_priority"], -SEV.index(v["max_severity"]), v["call_id"]))
        else:
            items.sort(key=lambda v: (-SEV.index(v["max_severity"]), -len(v["findings"]), v["call_id"]))

        def reason(v: dict) -> str:
            viol = [f for f in v["findings"] if f["status"] == "violation"]
            if viol:
                return f'{viol[0]["rule_id"]}: {viol[0]["detail"]}' + (f"  (+{len(viol) - 1} more)" if len(viol) > 1 else "")
            return (v["review_reasons"] or ["no findings"])[0]
        return [{"call_id": v["call_id"], "decision": v["decision"], "max_severity": v["max_severity"],
                 "priority": v["review_priority"], "reason": reason(v),
                 "reviewed": self.reviewed.get(v["call_id"], {}).get("label")} for v in items[:1000]]

    def detail(self, call_id: str) -> dict:
        v = self.verdicts.get(call_id)
        if v is None:
            return {}
        call = self.calls.get(call_id) or self.calls.get(call_id.split("#")[0])
        turns = [{"idx": t.idx, "speaker": t.speaker.value, "text": redact(t.text), "start": t.start,
                  "asr_confidence": t.asr_confidence} for t in call.turns] if call else []
        meta = {}
        if call:
            meta = {"started_at": call.started_at.isoformat() if call.started_at else None, "borrower_id": call.borrower_id,
                    "lender": call.lender_name, "direction": call.direction, "source": call.source}
        return {"verdict": v, "turns": turns, "meta": meta, "review": self.reviewed.get(call_id)}

    def rejected(self) -> list[dict]:
        p = self.out / "rejected.jsonl"
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []

    def record(self, body: dict) -> dict:
        if body.get("label") not in ("confirmed_violation", "false_alarm", "escalate"):
            raise ValueError("label must be confirmed_violation | false_alarm | escalate")
        if body.get("call_id") not in self.verdicts:
            raise ValueError("unknown call_id")
        entry = {"call_id": body["call_id"], "label": body["label"], "note": str(body.get("note", ""))[:500],
                 "reviewed_at": _now(), "policy_version": self.verdicts[body["call_id"]].get("policy_version")}
        with self.lock:
            with self.decisions_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
            self.reviewed[entry["call_id"]] = entry
        return entry


# ===================================================================== runs
class RunStore:
    def __init__(self, root: Path, policy_path: Optional[str], model_path: Optional[str], workers: int):
        from .pipeline import build_auditor
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.models_dir = root / "_models"  # inside the mounted volume so retrained models persist
        self.models_dir.mkdir(parents=True, exist_ok=True)
        current = self.models_dir / "current.json"
        if current.exists():  # a retrained model survives restarts
            model_path = json.loads(current.read_text(encoding="utf-8"))["path"]
        self.policy_path, self.model_path, self.workers = policy_path, model_path, workers
        self.auditor = build_auditor(policy_path, model_path)  # loaded once
        self.retrain_state: dict[str, Any] = {"status": "idle"}
        self.jobs = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audit")
        self.lock = threading.Lock()
        self.views: dict[str, RunView] = {}
        # runs interrupted by a restart are marked failed (never left "running" forever)
        for meta in self.list():
            if meta["status"] in ("queued", "running"):
                self._update(meta["id"], status="failed", error="server restarted while this audit was running; please re-upload")

    # ---- metadata
    def _dir(self, run_id: str) -> Path:
        if not RUN_ID_RE.match(run_id or ""):
            raise KeyError("bad run id")
        d = self.root / run_id
        if not d.exists():
            raise KeyError("run not found")
        return d

    def meta(self, run_id: str) -> dict:
        return json.loads((self._dir(run_id) / "meta.json").read_text(encoding="utf-8"))

    def _update(self, run_id: str, **kw: Any) -> dict:
        with self.lock:
            p = self._dir(run_id) / "meta.json"
            m = json.loads(p.read_text(encoding="utf-8"))
            m.update(kw)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(m, indent=1), encoding="utf-8")
            tmp.replace(p)  # atomic: readers never see a half-written file
            return m

    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.root.iterdir(), reverse=True):
            if d.is_dir() and (d / "meta.json").exists():
                try:
                    out.append(json.loads((d / "meta.json").read_text(encoding="utf-8")))
                except Exception:
                    continue
        return out

    # ---- lifecycle
    def create(self, name: str = "", mapping: str = "") -> dict:
        if mapping.strip():  # validate before creating anything: a bad mapping is a 400, not a failed run
            import yaml
            try:
                parsed = yaml.safe_load(mapping)
            except yaml.YAMLError as e:
                raise ValueError(f"mapping is not valid YAML: {str(e).splitlines()[0]}")
            if not isinstance(parsed, dict):
                raise ValueError("mapping must be a YAML mapping (fields:, turn_fields:, speakers:, ...)")
        run_id = f"r-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
        d = self.root / run_id
        (d / "input").mkdir(parents=True)
        if mapping.strip():
            (d / "mapping.yaml").write_text(mapping, encoding="utf-8")
        meta = {"id": run_id, "name": name.strip()[:80] or run_id, "created_at": _now(), "status": "created",
                "files": [], "audited": 0, "rejected": 0, "error": None, "decisions": None,
                "has_mapping": bool(mapping.strip())}
        (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return meta

    def add_file(self, run_id: str, name: str, stream, length: int) -> dict:
        m = self.meta(run_id)
        if m["status"] != "created":
            raise ValueError("files can only be added before the audit starts")
        fname = _safe_name(name)
        if Path(fname).suffix.lower() not in ALLOWED_EXT:
            raise ValueError(f"unsupported file type '{Path(fname).suffix}'. Use one of: {', '.join(sorted(ALLOWED_EXT))}")
        if length > MAX_UPLOAD_BYTES:
            raise ValueError(f"file larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
        target = self._dir(run_id) / "input" / fname
        remaining = length
        with target.open("wb") as fh:
            while remaining > 0:
                chunk = stream.read(min(1 << 20, remaining))
                if not chunk:
                    break
                fh.write(chunk)
                remaining -= len(chunk)
        files = [f for f in m["files"] if f["name"] != fname] + [{"name": fname, "bytes": length - remaining}]
        return self._update(run_id, files=files)

    def start(self, run_id: str, labels: Optional[Path] = None) -> dict:
        m = self.meta(run_id)
        if not m["files"]:
            raise ValueError("upload at least one file first")
        if m["status"] != "created":
            raise ValueError(f"run is already {m['status']}")
        m = self._update(run_id, status="queued", queued_at=_now())
        self.jobs.submit(self._execute, run_id, labels)
        return m

    def sample(self, n: int = 1000) -> dict:
        """One-click demo data: synthetic calls from UNSEEN template families (+ ground truth)."""
        from .datagen.generator import GenConfig, generate, write_jsonl
        meta = self.create(name=f"Sample: {n} synthetic calls")
        calls, labels = generate(GenConfig(n_calls=n, seed=303, split="test"))
        write_jsonl(self._dir(meta["id"]) / "input" / "sample_calls.jsonl", calls)
        labels_path = self._dir(meta["id"]) / "labels.jsonl"
        write_jsonl(labels_path, labels)
        self._update(meta["id"], files=[{"name": "sample_calls.jsonl", "bytes": (self._dir(meta["id"]) / "input" / "sample_calls.jsonl").stat().st_size}])
        return self.start(meta["id"], labels=labels_path)

    def _execute(self, run_id: str, labels: Optional[Path]) -> None:
        from .evaluate import call_level, load_labels, render_markdown
        from .pipeline import run as run_pipeline, write_outputs
        d = self._dir(run_id)
        try:
            self._update(run_id, status="running", started_at=_now())
            mapping = d / "mapping.yaml"
            cfg = AdapterConfig.load(str(mapping) if mapping.exists() else None)
            last = [0.0]

            def progress(audited: int, rejected: int) -> None:
                if time.monotonic() - last[0] > 0.5:  # throttle metadata writes
                    last[0] = time.monotonic()
                    self._update(run_id, audited=audited, rejected=rejected)

            res = run_pipeline(iter_records(d / "input", cfg), self.auditor, workers=self.workers,
                               policy_path=self.policy_path, model_path=self.model_path, progress=progress)
            summary = write_outputs(res, d / "out")
            call_eval = call_level(res.verdicts, load_labels(labels)) if labels and labels.exists() else None
            if call_eval:
                (d / "out" / "evaluation.json").write_text(json.dumps(call_eval, indent=2), encoding="utf-8")
            (d / "out" / "report.md").write_text(render_markdown(summary, call_eval, None, None, {"run_id": run_id}), encoding="utf-8")
            self._update(run_id, status="done", finished_at=_now(), audited=summary["audited_calls"],
                         rejected=summary["rejected_records"], duplicates=summary["exact_duplicates"],
                         decisions=summary["decisions"], input_records=summary["input_records"],
                         wall_seconds=summary["wall_seconds"])
        except Exception as e:
            log.error("run %s failed: %s", run_id, traceback.format_exc())
            self._update(run_id, status="failed", error=f"{type(e).__name__}: {e}", finished_at=_now())

    # ---- human feedback -> new model version
    def feedback_stats(self) -> dict:
        from .feedback import collect
        rows, report = collect(self.root)
        return {"model_version": self.auditor.model_version, "human_rows": len(rows), **report, "retrain": self.retrain_state}

    def retrain(self) -> dict:
        if self.retrain_state.get("status") == "running":
            raise ValueError("retraining already in progress")
        self.retrain_state = {"status": "running", "started_at": _now()}
        self.jobs.submit(self._retrain)
        return self.retrain_state

    def _retrain(self) -> None:
        from .feedback import retrain
        from .pipeline import build_auditor
        try:
            out = self.models_dir / f"model-{datetime.now().strftime('%Y%m%d-%H%M%S')}.pkl"
            report = retrain(self.root, out, self.policy_path)
            if report["human_rows"] == 0:
                out.unlink(missing_ok=True)
                self.retrain_state = {"status": "skipped", "reason": "no confirmed/false-alarm decisions on AI findings yet", "at": _now()}
                return
            new = build_auditor(self.policy_path, str(out))
            self.auditor, self.model_path = new, str(out)  # hot swap: next audit uses the new model
            (self.models_dir / "current.json").write_text(json.dumps({"path": str(out), "version": new.model_version, "at": _now()}), encoding="utf-8")
            self.retrain_state = {"status": "done", "at": _now(), **{k: report[k] for k in ("human_rows", "model_version", "decisions")},
                                  "policy_feedback": len(report["policy_feedback"])}
        except Exception as e:
            log.error("retrain failed: %s", traceback.format_exc())
            self.retrain_state = {"status": "failed", "error": f"{type(e).__name__}: {e}", "at": _now()}

    def view(self, run_id: str) -> RunView:
        m = self.meta(run_id)
        if m["status"] != "done":
            raise ValueError(f"run is {m['status']}")
        with self.lock:
            if run_id not in self.views:
                self.views[run_id] = RunView(self._dir(run_id))
            return self.views[run_id]

    def delete(self, run_id: str) -> None:
        m = self.meta(run_id)
        if m["status"] in ("queued", "running"):
            raise ValueError("cannot delete a run that is still auditing")
        with self.lock:
            self.views.pop(run_id, None)
        shutil.rmtree(self._dir(run_id))


# ===================================================================== HTTP
def make_handler(store: RunStore):
    info = {"policy_version": store.auditor.policy.stamp, "model_version": store.auditor.model_version,
            "formats": sorted(ALLOWED_EXT), "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024)}

    class Handler(BaseHTTPRequestHandler):
        server_version = "VoiceGuard/1.0"

        def log_message(self, fmt, *args):
            log.info("%s %s", self.address_string(), fmt % args)

        def _send(self, code: int, body: bytes, ctype: str, extra: Optional[dict] = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _body_json(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def _route(self, method: str) -> None:
            u = urlparse(self.path)
            q = parse_qs(u.query)
            parts = [p for p in u.path.split("/") if p]
            try:
                if method == "GET" and u.path in ("/", "/index.html"):
                    return self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
                if parts[:1] != ["api"]:
                    return self._json({"error": "not found"}, 404)
                p = parts[1:]
                if method == "GET" and p == ["health"]:
                    return self._json({"ok": True, **info, "model_version": store.auditor.model_version})
                if method == "GET" and p == ["runs"]:
                    return self._json(store.list())
                if method == "POST" and p == ["runs"]:
                    b = self._body_json()
                    return self._json(store.create(b.get("name", ""), b.get("mapping", "")), 201)
                if method == "GET" and p == ["model"]:
                    return self._json(store.feedback_stats())
                if method == "POST" and p == ["retrain"]:
                    return self._json(store.retrain(), 202)
                if method == "POST" and p == ["sample"]:
                    return self._json(store.sample(int(self._body_json().get("n", 1000))), 202)
                if len(p) >= 2 and p[0] == "runs":
                    rid, rest = p[1], p[2:]
                    if method == "GET" and not rest:
                        return self._json(store.meta(rid))
                    if method == "DELETE" and not rest:
                        store.delete(rid)
                        return self._json({"deleted": rid})
                    if method == "PUT" and rest == ["files"]:
                        n = int(self.headers.get("Content-Length") or 0)
                        return self._json(store.add_file(rid, q.get("name", ["upload.jsonl"])[0], self.rfile, n))
                    if method == "POST" and rest == ["start"]:
                        return self._json(store.start(rid), 202)
                    if method == "GET" and rest == ["summary"]:
                        return self._json(store.view(rid).summary_payload())
                    if method == "GET" and rest == ["queue"]:
                        return self._json(store.view(rid).listing(q))
                    if method == "GET" and rest == ["call"]:
                        return self._json(store.view(rid).detail(q.get("id", [""])[0]))
                    if method == "GET" and rest == ["rejected"]:
                        return self._json(store.view(rid).rejected())
                    if method == "POST" and rest == ["review"]:
                        return self._json(store.view(rid).record(self._body_json()))
                    if method == "GET" and len(rest) == 2 and rest[0] == "download" and rest[1] in DOWNLOADABLE:
                        f = store._dir(rid) / "out" / rest[1]
                        if not f.exists():
                            return self._json({"error": "file not produced for this run"}, 404)
                        return self._send(200, f.read_bytes(), "application/octet-stream",
                                          {"Content-Disposition": f'attachment; filename="{rid}-{rest[1]}"'})
                return self._json({"error": "not found"}, 404)
            except KeyError as e:
                return self._json({"error": str(e).strip("'")}, 404)
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
            except Exception as e:  # never kill the server thread
                log.error("unhandled: %s", traceback.format_exc())
                return self._json({"error": f"internal error: {type(e).__name__}"}, 500)

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

        def do_PUT(self):
            self._route("PUT")

        def do_DELETE(self):
            self._route("DELETE")

    return Handler


def serve(runs: str, host: str, port: int, policy: Optional[str], model: Optional[str], workers: int) -> None:
    store = RunStore(Path(runs), policy, model, workers)
    srv = ThreadingHTTPServer((host, port), make_handler(store))
    srv.daemon_threads = True
    shown = "localhost" if host in ("0.0.0.0", "127.0.0.1", "::") else host
    print(f"VoiceGuard is running: open http://{shown}:{port}   (runs stored in {Path(runs).resolve()}; Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main() -> None:
    ap = argparse.ArgumentParser(description="VoiceGuard web service")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    from .cli import DEFAULT_MODEL
    serve(a.runs, a.host, a.port, a.policy, a.model or str(DEFAULT_MODEL), a.workers)


if __name__ == "__main__":
    main()
