"""Web service: upload -> audit -> review -> retrain, over real HTTP."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from voiceguard.dashboard import RunStore, make_handler

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory, clf):
    model = tmp_path_factory.mktemp("m") / "model.pkl"
    clf.save(model)
    store = RunStore(tmp_path_factory.mktemp("runs"), None, str(model), workers=1)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def call(base, method, path, body=None, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def wait_done(base, rid, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        _, m = call(base, "GET", f"/api/runs/{rid}")
        if m["status"] in ("done", "failed"):
            return m
        time.sleep(0.2)
    raise AssertionError("run did not finish")


def test_upload_audit_review_flow(server):
    code, run = call(server, "POST", "/api/runs", {"name": "t"})
    assert code == 201
    rid = run["id"]
    sample = (ROOT / "examples" / "try_me.txt").read_bytes()
    assert call(server, "PUT", f"/api/runs/{rid}/files?name=calls.txt", raw=sample)[0] == 200
    assert call(server, "PUT", f"/api/runs/{rid}/files?name=evil.exe", raw=b"x")[0] == 400
    assert call(server, "PUT", f"/api/runs/{rid}/files?name=../../escape.txt", raw=b"Agent: hi")[1]["files"][-1]["name"] == "escape.txt"
    assert call(server, "POST", f"/api/runs/{rid}/start")[0] == 202
    m = wait_done(server, rid)
    assert m["status"] == "done" and m["audited"] >= 5
    _, s = call(server, "GET", f"/api/runs/{rid}/summary")
    assert s["accounted_for"] is True
    _, q = call(server, "GET", f"/api/runs/{rid}/queue?decision=VIOLATION")
    assert any(x["call_id"] == "DEMO-3-wrong-person" for x in q)
    _, d = call(server, "GET", f"/api/runs/{rid}/call?id=DEMO-3-wrong-person")
    assert d["turns"] and d["verdict"]["decision"] == "VIOLATION"
    assert call(server, "POST", f"/api/runs/{rid}/review", {"call_id": "DEMO-3-wrong-person", "label": "confirmed_violation"})[0] == 200
    assert call(server, "POST", f"/api/runs/{rid}/review", {"call_id": "DEMO-3-wrong-person", "label": "whatever"})[0] == 400
    assert call(server, "POST", f"/api/runs/{rid}/start")[0] == 400  # cannot restart a finished run


def test_bad_ids_and_mapping_rejected(server):
    assert call(server, "GET", "/api/runs/../../etc")[0] == 404
    assert call(server, "POST", "/api/runs", {"mapping": "fields: [unclosed"})[0] == 400


def test_sample_and_retrain(server):
    code, m = call(server, "POST", "/api/sample", {"n": 200})
    assert code == 202
    m = wait_done(server, m["id"])
    _, q = call(server, "GET", f"/api/runs/{m['id']}/queue?decision=ALL")
    model_items = []
    for it in q:
        _, d = call(server, "GET", f"/api/runs/{m['id']}/call?id={it['call_id']}")
        if any(f["rule_id"].startswith("model:") for f in d["verdict"]["findings"]):
            model_items.append(it["call_id"])
        if len(model_items) == 4:
            break
    for i, cid in enumerate(model_items):
        call(server, "POST", f"/api/runs/{m['id']}/review", {"call_id": cid, "label": "false_alarm" if i % 2 else "confirmed_violation"})
    _, before = call(server, "GET", "/api/model")
    assert before["human_rows"] >= 1
    assert call(server, "POST", "/api/retrain")[0] == 202
    for _ in range(100):
        _, st = call(server, "GET", "/api/model")
        if st["retrain"]["status"] != "running":
            break
        time.sleep(0.2)
    assert st["retrain"]["status"] == "done"
    assert st["model_version"] != before["model_version"]  # hot-swapped, new version stamp
