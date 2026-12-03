"""Input adapter: unseen formats must parse, broken records must be rejected WITH a reason."""
from __future__ import annotations

import json
from pathlib import Path

from voiceguard.adapters import AdapterConfig, iter_from_objects, iter_records, parse_datetime
from voiceguard.models import Call, RejectedRecord, Speaker


def _one(obj, cfg=None):
    return next(iter_from_objects([obj], cfg))


def test_alias_fields_and_speaker_labels():
    c = _one({"uuid": "X", "utterances": [{"role": "bot", "content": "hi"}, {"role": "User", "content": "hello"}]})
    assert isinstance(c, Call) and c.call_id == "X"
    assert [t.speaker for t in c.turns] == [Speaker.AGENT, Speaker.CUSTOMER]


def test_nested_metadata_and_ms_offsets():
    c = _one({"id": "N", "metadata": {"start_time": "2026-11-10T10:00:00Z", "customerId": "B7"},
              "segments": [{"speaker": "agent", "text": "a", "start_ms": 1000, "end_ms": 2500},
                           {"speaker": "customer", "text": "b", "start_ms": 40000, "end_ms": 41000}]})
    assert c.borrower_id == "B7" and c.started_at.utcoffset().total_seconds() == 0
    assert c.turns[0].start == 1.0 and c.turns[1].end == 41.0


def test_transcript_as_text_with_wrapped_lines():
    c = _one({"call_id": "T", "transcript": "Agent: hello there\nthis continues\nCustomer: ok"})
    assert len(c.turns) == 2 and c.turns[0].text == "hello there this continues"


def test_missing_id_is_derived_from_content_not_rejected():
    c = _one({"turns": [{"speaker": "agent", "text": "hi"}]})
    assert isinstance(c, Call) and c.call_id.startswith("anon-")


def test_rejections_have_reasons():
    for obj, reason in [([1, 2], "not a JSON object"), ({"call_id": "E", "turns": []}, "empty"), ({"call_id": "N"}, "no transcript")]:
        r = _one(obj)
        assert isinstance(r, RejectedRecord) and reason in r.reason


def test_mapping_config_for_unknown_vendor(tmp_path: Path):
    cfg_path = tmp_path / "m.yaml"
    cfg_path.write_text("fields:\n  call_id: meta.ref\n  turns: payload.lines\nturn_fields:\n  speaker: who\n  text: said\nspeakers:\n  A: agent\n  B: customer\n")
    obj = {"meta": {"ref": "V-1"}, "payload": {"lines": [{"who": "A", "said": "hello"}, {"who": "B", "said": "hi"}]}}
    c = _one(obj, AdapterConfig.load(str(cfg_path)))
    assert c.call_id == "V-1" and [t.speaker for t in c.turns] == [Speaker.AGENT, Speaker.CUSTOMER]


def test_datetime_formats():
    for v in ("2026-11-10T10:00:00+05:30", "2026-11-10 10:00:00", "10/11/2026 10:00", 1794400000, "1794400000000"):
        assert parse_datetime(v, None, "Asia/Kolkata") is not None
    assert parse_datetime("not a date", None, "Asia/Kolkata") is None


def test_all_file_formats(tmp_path: Path):
    calls = [{"call_id": f"C{i}", "turns": [{"speaker": "agent", "text": "hello"}, {"speaker": "customer", "text": "hi"}]} for i in range(3)]
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(c) for c in calls) + "\n{broken\n")
    (tmp_path / "b.json").write_text(json.dumps({"calls": calls}))
    (tmp_path / "c.csv").write_text("call_id,speaker,text\nZ1,agent,hello\nZ1,customer,hi\nZ2,bot,hey\n")
    (tmp_path / "d.txt").write_text("=== T1 ===\nAgent: hello\nCustomer: hi\n\n=== T2 ===\nAgent: bye\n")
    recs = list(iter_records(tmp_path))
    calls_out = [r for r in recs if isinstance(r, Call)]
    rejected = [r for r in recs if isinstance(r, RejectedRecord)]
    assert len(calls_out) == 3 + 3 + 2 + 2
    assert len(rejected) == 1 and "invalid JSON" in rejected[0].reason


def test_generated_vendor_variants_parse(tmp_path: Path):
    from voiceguard.datagen.generator import GenConfig, generate, write_variants
    calls, _ = generate(GenConfig(n_calls=40, seed=5))
    write_variants(tmp_path, calls)
    for name in ("vendor_nested.json", "per_turn.csv", "transcripts.txt"):
        recs = list(iter_records(tmp_path / name))
        assert all(isinstance(r, Call) for r in recs) and len(recs) == 30, name
