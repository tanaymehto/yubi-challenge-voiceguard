"""Input adapter layer: arbitrary vendor formats -> canonical `Call` objects.

Supported without configuration:
  * .jsonl / .ndjson  one call per line (streamed, constant memory)
  * .json             a list of calls, {"calls": [...]}, or a single call object
  * .csv / .tsv       one row per call (transcript column) OR one row per turn
  * .txt              "Agent: ... / Customer: ..." blocks, calls separated by
                      "=== <call_id> ===" headers or blank lines
  * a directory       every supported file inside it, sorted by name

Unknown field names are resolved through an alias table; anything else can be
mapped with a small YAML mapping file (configs/mappings/*.yaml) - no code change.

Contract: every input record ends up EITHER as a Call OR as a RejectedRecord
with a reason. Nothing is silently dropped (invariant: totality).
"""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from functools import lru_cache
from typing import Any, Iterable, Iterator, Optional, Union
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml

from .models import Call, RejectedRecord, Speaker, Turn, compute_content_hash

Record = Union[Call, RejectedRecord]

# ----------------------------------------------------------------- alias table
FIELD_ALIASES: dict[str, list[str]] = {
    "call_id": ["call_id", "callid", "id", "call_uuid", "uuid", "conversation_id", "session_id", "recording_id"],
    "turns": ["turns", "transcript", "utterances", "conversation", "messages", "dialogue", "dialog", "segments", "transcription"],
    "started_at": ["started_at", "start_time", "call_start", "call_started_at", "timestamp", "call_time", "datetime", "created_at", "date_time", "starttime"],
    "borrower_tz": ["borrower_tz", "timezone", "tz", "customer_timezone", "time_zone"],
    "borrower_id": ["borrower_id", "customer_id", "account_id", "loan_id", "loan_account", "user_id", "borrower", "phone_hash", "msisdn_hash"],
    "lender_name": ["lender_name", "lender", "bank", "company", "institution", "client_name", "nbfc"],
    "direction": ["direction", "call_direction", "call_type_direction"],
    "consent_off_hours": ["consent_off_hours", "borrower_consent", "off_hours_consent", "callback_requested", "consent"],
    "language": ["language", "lang", "locale"],
}
TURN_ALIASES: dict[str, list[str]] = {
    "speaker": ["speaker", "role", "from", "participant", "speaker_label", "channel", "party", "who"],
    "text": ["text", "content", "utterance", "message", "transcript", "value", "sentence"],
    "start": ["start", "start_time", "begin", "offset", "ts", "start_sec", "start_ms"],
    "end": ["end", "end_time", "stop", "end_sec", "end_ms"],
    "asr_confidence": ["asr_confidence", "confidence", "conf", "score"],
}
SPEAKER_ALIASES: dict[str, Speaker] = {
    **{k: Speaker.AGENT for k in ["agent", "bot", "ai", "assistant", "voicebot", "voice_bot", "voice_agent", "va", "system_agent", "executive", "collector"]},
    **{k: Speaker.CUSTOMER for k in ["customer", "user", "borrower", "human", "client", "callee", "debtor", "guarantor", "caller_customer"]},
}
TEXT_LINE_RE = re.compile(r"^\s*\[?([A-Za-z_ ]{1,20})\]?\s*[:\-–>]\s*(.*)$")
CALL_HEADER_RE = re.compile(r"^\s*={3,}\s*(.*?)\s*={3,}\s*$")


@dataclass
class AdapterConfig:
    """Optional overrides loaded from a mapping YAML."""
    fields: dict[str, str] = field(default_factory=dict)        # canonical -> dotted path
    turn_fields: dict[str, str] = field(default_factory=dict)
    speakers: dict[str, str] = field(default_factory=dict)      # raw label -> agent|customer
    assume_timezone: str = "Asia/Kolkata"                       # for naive timestamps
    turn_time_unit: str = "auto"                                # auto | s | ms

    @classmethod
    def load(cls, path: Optional[str]) -> "AdapterConfig":
        if not path:
            return cls()
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(
            fields=data.get("fields", {}) or {},
            turn_fields=data.get("turn_fields", {}) or {},
            speakers={str(k).lower(): v for k, v in (data.get("speakers", {}) or {}).items()},
            assume_timezone=data.get("assume_timezone", "Asia/Kolkata"),
            turn_time_unit=data.get("turn_time_unit", "auto"),
        )


class AdapterError(ValueError):
    pass


# ------------------------------------------------------------------- helpers
_NON_ALNUM = re.compile(r"[^a-z0-9]")


@lru_cache(maxsize=4096)
def _norm_key_cached(k: str) -> str:
    return _NON_ALNUM.sub("", k.lower())


def _norm_key(k) -> str:
    return _norm_key_cached(str(k))


_ALIAS_NORM: dict[int, dict[str, list[str]]] = {}


def _alias_norm(aliases: dict[str, list[str]]) -> dict[str, list[str]]:
    key = id(aliases)
    if key not in _ALIAS_NORM:
        _ALIAS_NORM[key] = {c: [_norm_key(a) for a in al] for c, al in aliases.items()}
    return _ALIAS_NORM[key]


def _dig(obj: Any, dotted: str) -> Any:
    cur = obj
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return None
    return cur


class _Keyed:
    """A record with its keys normalised ONCE (instead of once per field lookup)."""
    __slots__ = ("obj", "norm", "_nested")

    def __init__(self, obj: dict):
        self.obj = obj
        self.norm = {_norm_key(k): v for k, v in obj.items()}
        self._nested: Optional[list[dict]] = None

    def nested(self) -> list[dict]:
        if self._nested is None:
            self._nested = [{_norm_key(k): x for k, x in v.items()} for v in self.obj.values() if isinstance(v, dict)]
        return self._nested


def _lookup(obj: Union[dict, "_Keyed"], canonical: str, aliases: dict[str, list[str]], overrides: dict[str, str]) -> Any:
    k = obj if isinstance(obj, _Keyed) else _Keyed(obj)
    if canonical in overrides:
        return _dig(k.obj, overrides[canonical])
    names = _alias_norm(aliases)[canonical]
    for alias in names:
        v = k.norm.get(alias)
        if v is not None and v != "":
            return v
    # one level of nesting (e.g. {"metadata": {"start_time": ...}})
    for nv in k.nested():
        for alias in names:
            x = nv.get(alias)
            if x is not None and x != "":
                return x
    return None


def _tz(name: Optional[str], fallback: str) -> ZoneInfo:
    for candidate in (name, fallback, "Asia/Kolkata"):
        if candidate:
            try:
                return ZoneInfo(str(candidate))
            except (ZoneInfoNotFoundError, ValueError):
                continue
    return ZoneInfo("UTC")


def parse_datetime(value: Any, tz_name: Optional[str], assume_tz: str) -> Optional[datetime]:
    """ISO-8601 strings, 'YYYY-MM-DD HH:MM[:SS]', epoch seconds or milliseconds."""
    if value is None or value == "":
        return None
    dt: Optional[datetime] = None
    if isinstance(value, (int, float)) or (isinstance(value, str) and re.fullmatch(r"\d{9,13}(\.\d+)?", value.strip())):
        num = float(value)
        if num > 1e11:  # milliseconds
            num /= 1000.0
        dt = datetime.fromtimestamp(num, tz=timezone.utc)
    elif isinstance(value, str):
        s = value.strip().replace("Z", "+00:00")
        for candidate in (s, s.replace("/", "-")):
            try:
                dt = datetime.fromisoformat(candidate)
                break
            except ValueError:
                continue
        if dt is None:
            for fmt in ("%d-%m-%Y %H:%M:%S", "%d-%m-%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%Y-%m-%d %I:%M %p"):
                try:
                    dt = datetime.strptime(value.strip(), fmt)
                    break
                except ValueError:
                    continue
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_tz(tz_name, assume_tz))
    return dt


def _parse_offset(value: Any, unit: str) -> Optional[float]:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        v = value.strip()
        m = re.fullmatch(r"(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)", v)
        if m:
            h = int(m.group(1) or 0)
            return h * 3600 + int(m.group(2)) * 60 + float(m.group(3))
        try:
            value = float(v.rstrip("s"))
        except ValueError:
            return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if unit == "ms":
        return f / 1000.0
    return f


def _speaker(raw: Any, cfg: AdapterConfig) -> Speaker:
    key = str(raw or "").strip().lower()
    if key in cfg.speakers:
        try:
            return Speaker(cfg.speakers[key])
        except ValueError:
            return Speaker.UNKNOWN
    if key in SPEAKER_ALIASES:
        return SPEAKER_ALIASES[key]
    nk = _norm_key(key)
    for alias, sp in SPEAKER_ALIASES.items():
        if len(alias) > 2 and alias in nk:
            return sp
    return Speaker.UNKNOWN


def _bool(v: Any) -> Optional[bool]:
    if v is None or v == "":
        return None
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"1", "true", "yes", "y", "t"}:
        return True
    if s in {"0", "false", "no", "n", "f"}:
        return False
    return None


def parse_text_transcript(text: str, cfg: AdapterConfig) -> list[dict]:
    """'Agent: hello\\nCustomer: hi' -> list of raw turn dicts. Lines without a
    speaker prefix are appended to the previous turn (wrapped lines)."""
    turns: list[dict] = []
    for line in str(text).splitlines():
        if not line.strip():
            continue
        m = TEXT_LINE_RE.match(line)
        if m and _speaker(m.group(1), cfg) != Speaker.UNKNOWN:
            turns.append({"speaker": m.group(1), "text": m.group(2).strip()})
        elif m and len(m.group(1).split()) <= 2 and not turns:
            turns.append({"speaker": m.group(1), "text": m.group(2).strip()})
        elif turns:
            turns[-1]["text"] = (turns[-1]["text"] + " " + line.strip()).strip()
        else:
            turns.append({"speaker": "unknown", "text": line.strip()})
    return turns


def _build_turns(raw_turns: Any, cfg: AdapterConfig) -> tuple[Turn, ...]:
    if isinstance(raw_turns, str):
        raw_turns = parse_text_transcript(raw_turns, cfg)
    if not isinstance(raw_turns, list):
        raise AdapterError("turns field is neither a list nor a transcript string")
    keyed_turns = [(_Keyed(rt) if isinstance(rt, dict) else rt) for rt in raw_turns]
    unit = cfg.turn_time_unit
    if unit == "auto":
        # heuristic: if any start offset > 36000 (10 h) it is almost certainly ms
        starts = []
        for rt in keyed_turns:
            if isinstance(rt, _Keyed):
                v = _lookup(rt, "start", TURN_ALIASES, cfg.turn_fields)
                if isinstance(v, (int, float)):
                    starts.append(v)
        unit = "ms" if starts and max(starts) > 36000 else "s"
    out: list[Turn] = []
    for i, rt in enumerate(keyed_turns):
        if isinstance(rt, str):
            parsed = parse_text_transcript(rt, cfg) or [{"speaker": "unknown", "text": rt}]
            for p in parsed:
                out.append(Turn(idx=len(out), speaker=_speaker(p["speaker"], cfg), text=p["text"]))
            continue
        if not isinstance(rt, _Keyed):
            raise AdapterError(f"turn {i} is not an object")
        text = _lookup(rt, "text", TURN_ALIASES, cfg.turn_fields)
        if text is None:
            continue  # e.g. silence/metadata events; not a spoken turn
        conf = _lookup(rt, "asr_confidence", TURN_ALIASES, cfg.turn_fields)
        try:
            conf_f = float(conf) if conf is not None else None
            if conf_f is not None and conf_f > 1.0:
                conf_f = conf_f / 100.0  # percent
        except (TypeError, ValueError):
            conf_f = None
        out.append(Turn(
            idx=len(out),
            speaker=_speaker(_lookup(rt, "speaker", TURN_ALIASES, cfg.turn_fields), cfg),
            text=str(text),
            start=_parse_offset(_lookup(rt, "start", TURN_ALIASES, cfg.turn_fields), unit),
            end=_parse_offset(_lookup(rt, "end", TURN_ALIASES, cfg.turn_fields), unit),
            asr_confidence=conf_f,
        ))
    return tuple(out)


def record_to_call(obj: Any, source: str, cfg: AdapterConfig) -> Record:
    preview = json.dumps(obj, ensure_ascii=False, default=str)[:200] if not isinstance(obj, str) else obj[:200]
    if not isinstance(obj, dict):
        return RejectedRecord(source, "record is not a JSON object", preview)
    try:
        keyed = _Keyed(obj)
        raw_turns = _lookup(keyed, "turns", FIELD_ALIASES, cfg.fields)
        if raw_turns is None:
            return RejectedRecord(source, "no transcript/turns field found", preview)
        turns = _build_turns(raw_turns, cfg)
        if not turns or not any(t.text.strip() for t in turns):
            return RejectedRecord(source, "transcript is empty", preview)
        tz_name = _lookup(keyed, "borrower_tz", FIELD_ALIASES, cfg.fields)
        started = parse_datetime(_lookup(keyed, "started_at", FIELD_ALIASES, cfg.fields), tz_name, cfg.assume_timezone)
        cid = _lookup(keyed, "call_id", FIELD_ALIASES, cfg.fields)
        content_hash = compute_content_hash(str(cid or ""), turns, started)
        if cid is None or str(cid).strip() == "":
            cid = "anon-" + content_hash[:16]  # still audited; id derived from content
        direction = _lookup(keyed, "direction", FIELD_ALIASES, cfg.fields)
        return Call(
            call_id=str(cid),
            turns=turns,
            started_at=started,
            borrower_tz=str(tz_name) if tz_name else None,
            borrower_id=(str(v) if (v := _lookup(keyed, "borrower_id", FIELD_ALIASES, cfg.fields)) is not None else None),
            lender_name=(str(v) if (v := _lookup(keyed, "lender_name", FIELD_ALIASES, cfg.fields)) is not None else None),
            direction=str(direction).lower() if direction else None,
            consent_off_hours=_bool(_lookup(keyed, "consent_off_hours", FIELD_ALIASES, cfg.fields)),
            language=(str(v) if (v := _lookup(keyed, "language", FIELD_ALIASES, cfg.fields)) is not None else None),
            content_hash=content_hash,
            source=source,
        )
    except AdapterError as e:
        return RejectedRecord(source, str(e), preview)
    except Exception as e:  # never let one bad record kill the stream
        return RejectedRecord(source, f"unexpected parse error: {type(e).__name__}: {e}", preview)


# -------------------------------------------------------------- file readers
def _iter_jsonl(path: Path, cfg: AdapterConfig) -> Iterator[Record]:
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            src = f"{path.name}:{lineno}"
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                yield RejectedRecord(src, f"invalid JSON: {e.msg}", line[:200])
                continue
            yield record_to_call(obj, src, cfg)


def _iter_json(path: Path, cfg: AdapterConfig) -> Iterator[Record]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # maybe it is actually JSONL with a .json extension
        yield from _iter_jsonl(path, cfg)
        return
    if isinstance(data, dict):
        for key in ("calls", "data", "records", "items", "conversations"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    items = data if isinstance(data, list) else [data]
    for i, obj in enumerate(items):
        yield record_to_call(obj, f"{path.name}[{i}]", cfg)


def _iter_csv(path: Path, cfg: AdapterConfig) -> Iterator[Record]:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    dialect = "excel-tab" if path.suffix.lower() == ".tsv" else "excel"
    reader = csv.DictReader(io.StringIO(raw), dialect=dialect)
    rows = list(reader)
    if not rows:
        return
    headers = {_norm_key(h) for h in (reader.fieldnames or [])}
    has_turns_col = any(_norm_key(a) in headers for a in FIELD_ALIASES["turns"] if a not in ("transcript",)) or "transcript" in headers
    has_speaker_col = any(_norm_key(a) in headers for a in TURN_ALIASES["speaker"])
    if has_speaker_col:
        # one row per turn -> group by call id (order of first appearance kept)
        groups: dict[str, list[tuple[int, dict]]] = {}
        for i, row in enumerate(rows, 2):
            cid = _lookup(row, "call_id", FIELD_ALIASES, cfg.fields)
            if cid is None:
                yield RejectedRecord(f"{path.name}:{i}", "turn row without call id", json.dumps(row)[:200])
                continue
            groups.setdefault(str(cid), []).append((i, row))
        for cid, items in groups.items():
            first = items[0][1]
            obj = {k: v for k, v in first.items()}
            obj["turns"] = [r for _, r in items]
            # remove turn-level columns from the call-level object so aliases don't collide
            yield record_to_call(obj, f"{path.name}:{items[0][0]}", cfg)
    elif has_turns_col:
        for i, row in enumerate(rows, 2):
            yield record_to_call(dict(row), f"{path.name}:{i}", cfg)
    else:
        yield RejectedRecord(path.name, "CSV has neither a transcript column nor per-turn speaker column", ",".join(reader.fieldnames or [])[:200])


def _iter_txt(path: Path, cfg: AdapterConfig) -> Iterator[Record]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    blocks: list[tuple[Optional[str], list[str], int]] = []
    current: list[str] = []
    cid: Optional[str] = None
    start_line = 1
    for lineno, line in enumerate(text.splitlines(), 1):
        header = CALL_HEADER_RE.match(line)
        if header:
            if current:
                blocks.append((cid, current, start_line))
            cid, current, start_line = header.group(1) or None, [], lineno
            continue
        if not line.strip() and current and cid is None:
            blocks.append((cid, current, start_line))
            current, start_line = [], lineno + 1
            continue
        if line.strip():
            current.append(line)
    if current:
        blocks.append((cid, current, start_line))
    for cid, lines, ln in blocks:
        meta: dict[str, Any] = {}
        body = []
        for line in lines:  # optional "# key: value" metadata lines
            m = re.match(r"^\s*#\s*([A-Za-z_]+)\s*:\s*(.+)$", line)
            if m:
                meta[m.group(1)] = m.group(2).strip()
            else:
                body.append(line)
        obj = {**meta, "turns": "\n".join(body)}
        if cid:
            obj["call_id"] = cid
        yield record_to_call(obj, f"{path.name}:{ln}", cfg)


READERS = {".jsonl": _iter_jsonl, ".ndjson": _iter_jsonl, ".json": _iter_json, ".csv": _iter_csv, ".tsv": _iter_csv, ".txt": _iter_txt}


def iter_records(path: Union[str, Path], cfg: Optional[AdapterConfig] = None) -> Iterator[Record]:
    """Stream Calls / RejectedRecords from a file or directory."""
    cfg = cfg or AdapterConfig()
    p = Path(path)
    if p.is_dir():
        for child in sorted(p.iterdir()):
            if child.is_file() and child.suffix.lower() in READERS:
                yield from iter_records(child, cfg)
        return
    if not p.exists():
        raise FileNotFoundError(str(p))
    reader = READERS.get(p.suffix.lower())
    if reader is None:
        # sniff: JSON-ish first char -> json/jsonl, else text
        head = p.read_text(encoding="utf-8-sig", errors="replace")[:1].strip()
        reader = _iter_jsonl if head in ("{", "[") else _iter_txt
    yield from reader(p, cfg)


def iter_from_objects(objs: Iterable[Any], cfg: Optional[AdapterConfig] = None, source: str = "memory") -> Iterator[Record]:
    cfg = cfg or AdapterConfig()
    for i, o in enumerate(objs):
        yield record_to_call(o, f"{source}[{i}]", cfg)
