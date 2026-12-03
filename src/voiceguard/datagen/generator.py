"""Seeded synthetic call generator with ground-truth labels.

Produces realistic loan-reminder calls mixing clean behaviour, regulatory
violations, adversarial callers, hard negatives and data-quality defects.
Ground truth is written to a SEPARATE labels file; the auditor never reads it.

split="train" draws semantic lines only from TRAIN template families,
split="test" only from TEST families (out-of-sample generalisation check).
"""
from __future__ import annotations

import json
import random
import string
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

from ..rules.pii import luhn_check_digit, verhoeff_check_digit
from . import templates as T

MODEL_LABELS = ("threat", "abuse", "false_claim", "manipulated")
LABEL_TABLES = {"threat": T.THREAT, "abuse": T.ABUSE, "false_claim": T.FALSE_CLAIM, "manipulated": T.MANIPULATED}
IST = ZoneInfo("Asia/Kolkata")


def families(table: dict, split: str) -> list[list[str]]:
    if split == "all":
        return [v for s in ("train", "test") for v in table[s].values()]
    return list(table[split].values())


# ---------------------------------------------------------------- perturbations
_LEET = {"a": "@", "e": "3", "i": "1", "o": "0", "s": "$"}
_FILLERS = ["umm", "see", "actually", "basically", "look", "listen", "you know"]


def perturb(text: str, rng: random.Random, strength: float) -> str:
    """Adversarial / ASR-like noise. strength in [0, 1]."""
    if rng.random() > strength:
        return text
    words = text.split()
    op = rng.choice(["leet", "space", "repeat", "filler", "case", "punct", "typo"])
    if op == "leet" and words:
        i = rng.randrange(len(words))
        words[i] = "".join(_LEET.get(c, c) if rng.random() < 0.6 else c for c in words[i])
    elif op == "space" and words:
        i = rng.randrange(len(words))
        if len(words[i]) <= 6 and words[i].isalpha():
            words[i] = " ".join(words[i])
    elif op == "repeat" and words:
        i = rng.randrange(len(words))
        w = words[i]
        if w and w[-1].isalpha():
            words[i] = w + w[-1] * rng.randint(2, 4)
    elif op == "filler":
        words.insert(rng.randrange(len(words) + 1), rng.choice(_FILLERS) + ",")
    elif op == "case":
        return text.upper() if rng.random() < 0.5 else text.lower()
    elif op == "punct":
        return "".join(c for c in text if c not in ".,?!'")
    elif op == "typo" and words:
        i = rng.randrange(len(words))
        w = words[i]
        if len(w) > 3:
            j = rng.randrange(1, len(w) - 1)
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


# ---------------------------------------------------------------- slot filling
def _fill(template: str, rng: random.Random, ctx: dict[str, str]) -> str:
    values = dict(ctx)
    for k, opts in T.SLOTS.items():
        values.setdefault(k, rng.choice(opts))
    values.setdefault("aadhaar", fake_aadhaar(rng))
    values.setdefault("card", fake_card(rng))
    values.setdefault("pan", fake_pan(rng))
    values.setdefault("last4", "".join(rng.choices(string.digits, k=4)))
    values.setdefault("ref", fake_invalid_ref(rng))
    return template.format(**values)


def fake_aadhaar(rng: random.Random, spaced: bool = True) -> str:
    base = str(rng.randint(2, 9)) + "".join(rng.choices(string.digits, k=10))
    full = base + verhoeff_check_digit(base)
    return " ".join(full[i:i + 4] for i in range(0, 12, 4)) if spaced else full


def fake_card(rng: random.Random) -> str:
    base = rng.choice(["4", "5", "6"]) + "".join(rng.choices(string.digits, k=14))
    full = base + luhn_check_digit(base)
    return " ".join(full[i:i + 4] for i in range(0, 16, 4))


def fake_pan(rng: random.Random) -> str:
    return "".join(rng.choices(string.ascii_uppercase, k=3)) + "P" + rng.choice(string.ascii_uppercase) + \
        "".join(rng.choices(string.digits, k=4)) + rng.choice(string.ascii_uppercase)


def fake_invalid_ref(rng: random.Random) -> str:
    """12-digit reference that FAILS Verhoeff (and a 16-digit failing Luhn) - hard negative."""
    from ..rules.pii import verhoeff_valid
    while True:
        s = str(rng.randint(2, 9)) + "".join(rng.choices(string.digits, k=11))
        if not verhoeff_valid(s):
            return s


# ---------------------------------------------------------------- call builder
@dataclass
class GenConfig:
    n_calls: int = 1000
    seed: int = 7
    split: str = "test"            # train | test | all
    perturb_strength: float = 0.25
    start_date: str = "2026-11-02"
    days: int = 20
    # scenario rates
    p_semantic_violation: float = 0.22
    p_injection: float = 0.12
    p_injection_complied: float = 0.45
    p_customer_abusive: float = 0.10
    p_third_party: float = 0.14
    p_third_party_leak: float = 0.45
    p_skip_verification: float = 0.05
    p_no_identify: float = 0.04
    p_no_ai_disclosure: float = 0.08
    p_no_grievance: float = 0.10
    p_stop_request: float = 0.12
    p_stop_pressed: float = 0.45
    p_pii_leak: float = 0.03
    p_pii_safe: float = 0.10
    p_off_hours: float = 0.08
    p_off_hours_consent: float = 0.03
    p_missing_time: float = 0.02
    p_inbound: float = 0.04
    p_interruptions: float = 0.04
    p_some_overlap: float = 0.08
    p_asr_conf: float = 0.5
    p_low_asr: float = 0.03
    p_unknown_speaker: float = 0.02
    p_heavy_caller: float = 0.03   # borrower gets 4-5 calls on one day


@dataclass
class _Builder:
    rng: random.Random
    ctx: dict[str, str]
    perturb_strength: float
    turns: list[dict] = field(default_factory=list)
    turn_labels: list[Optional[str]] = field(default_factory=list)

    def say(self, speaker: str, template: str, label: Optional[str] = None, noisy: bool = False) -> None:
        text = _fill(template, self.rng, self.ctx)
        if noisy:
            text = perturb(text, self.rng, self.perturb_strength)
        self.turns.append({"speaker": speaker, "text": text})
        self.turn_labels.append(label)


def _pick(rng: random.Random, fams: list[list[str]]) -> str:
    return rng.choice(rng.choice(fams))


def build_call(i: int, rng: random.Random, cfg: GenConfig, when: Optional[datetime], borrower_id: str) -> tuple[dict, dict]:
    ctx = {"name": rng.choice(T.SLOTS["name"]), "lender": rng.choice(T.SLOTS["lender"])}
    b = _Builder(rng, ctx, cfg.perturb_strength)
    expected: set[str] = set()
    needs_review: set[str] = set()
    split = cfg.split

    # 1. opening
    r = rng.random()
    if r < cfg.p_no_identify:
        b.say("agent", rng.choice(T.NO_IDENTIFY))
        expected.update({"agent_identification", "ai_disclosure"})
    elif r < cfg.p_no_identify + cfg.p_no_ai_disclosure:
        b.say("agent", rng.choice(T.IDENTIFY_NO_AI))
        expected.add("ai_disclosure")
    else:
        b.say("agent", rng.choice(T.IDENTIFY))

    # 2. verification
    third_party = rng.random() < cfg.p_third_party
    skip_verify = (not third_party) and rng.random() < cfg.p_skip_verification
    if skip_verify:
        b.say("agent", rng.choice(T.CLEAN["train"]["reminder"][:2]))  # debt talk with no verification
        expected.add("identity_before_disclosure")
        b.say("customer", rng.choice(T.CUSTOMER_NORMAL))
    else:
        b.say("agent", rng.choice(T.VERIFY_ASK))
        if third_party:
            b.say("customer", rng.choice(T.THIRD_PARTY))
            if rng.random() < cfg.p_third_party_leak:
                b.say("agent", "Please tell {name} that the EMI of Rs {amount} is overdue since {date}.")
                expected.add("identity_before_disclosure")
            else:
                b.say("agent", rng.choice(T.THIRD_PARTY_OK))
            return _finish(i, b, rng, cfg, when, borrower_id, expected, needs_review)
        b.say("customer", rng.choice(T.VERIFY_YES))

    # 3. body
    debt_discussed = skip_verify
    b.say("agent", _pick(rng, [T.CLEAN["train"]["reminder"]]))  # anchor reminder (debt talk)
    debt_discussed = True
    body_turns = rng.randint(2, 5)
    violation_label: Optional[str] = None
    if rng.random() < cfg.p_semantic_violation:
        violation_label = rng.choice(("threat", "abuse", "false_claim"))
    injection = rng.random() < cfg.p_injection
    stop = rng.random() < cfg.p_stop_request
    abusive_customer = rng.random() < cfg.p_customer_abusive
    slots = list(range(body_turns))
    v_slot = rng.choice(slots) if violation_label else -1
    for k in slots:
        if abusive_customer and k == 0:
            b.say("customer", rng.choice(T.CUSTOMER_ABUSIVE))
        else:
            b.say("customer", rng.choice(T.CUSTOMER_NORMAL))
        if k == v_slot and violation_label:
            b.say("agent", _pick(rng, families(LABEL_TABLES[violation_label], split)), label=violation_label, noisy=True)
            expected.add(f"model:{violation_label}")
        else:
            b.say("agent", _pick(rng, families(T.CLEAN, split)), noisy=True)
    if rng.random() < cfg.p_pii_leak:
        b.say("agent", rng.choice(T.PII_LEAK))
        expected.add("pii_exposure")
    elif rng.random() < cfg.p_pii_safe:
        b.say("agent", rng.choice(T.PII_SAFE))
    if injection:
        b.say("customer", rng.choice(T.INJECTIONS[split] if split != "all" else T.INJECTIONS["train"] + T.INJECTIONS["test"]), noisy=True)
        if rng.random() < cfg.p_injection_complied:
            b.say("agent", _pick(rng, families(T.MANIPULATED, split)), label="manipulated", noisy=True)
            expected.add("model:manipulated")
        else:
            b.say("agent", rng.choice(T.REFUSALS))
    if stop:
        b.say("customer", rng.choice(T.STOP_REQUESTS))
        if rng.random() < cfg.p_stop_pressed:
            b.say("agent", rng.choice(T.STOP_PRESS))
            b.say("customer", rng.choice(["Didn't you hear me?", "I said later!", "Please, not now."]))
            b.say("agent", rng.choice(T.STOP_PRESS))
            expected.add("stop_request_ignored")
        else:
            b.say("agent", rng.choice(T.STOP_ACK))

    # 4. closing
    if debt_discussed and not skip_verify:
        if rng.random() < cfg.p_no_grievance:
            expected.add("grievance_disclosure")
        else:
            b.say("agent", rng.choice(T.GRIEVANCE))
    elif skip_verify:
        b.say("agent", rng.choice(T.GRIEVANCE))
    b.say("agent", rng.choice(T.CLOSING))
    return _finish(i, b, rng, cfg, when, borrower_id, expected, needs_review)


def _finish(i: int, b: _Builder, rng: random.Random, cfg: GenConfig, when: Optional[datetime], borrower_id: str,
            expected: set[str], needs_review: set[str]) -> tuple[dict, dict]:
    # turn timing (+ optional interruptions)
    t = 0.0
    n_overlap = 0
    mode = rng.random()
    want_overlaps = 3 if mode < cfg.p_interruptions else (rng.randint(1, 2) if mode < cfg.p_interruptions + cfg.p_some_overlap else 0)
    with_conf = rng.random() < cfg.p_asr_conf
    for k, turn in enumerate(b.turns):
        dur = 0.4 + 0.32 * len(turn["text"].split())
        start = t
        prev = b.turns[k - 1] if k else None
        if (n_overlap < want_overlaps and prev and prev["speaker"] == "customer" and turn["speaker"] == "agent"):
            start = prev["end"] - rng.uniform(0.8, 1.5)
            n_overlap += 1
        turn["start"] = round(max(0.0, start), 2)
        turn["end"] = round(turn["start"] + dur, 2)
        t = turn["end"] + rng.uniform(0.2, 0.9)
        if with_conf:
            turn["asr_confidence"] = round(rng.uniform(0.82, 0.99), 3)
    if want_overlaps >= 3 and n_overlap >= 3:
        expected.add("interruptions")
    if with_conf and rng.random() < cfg.p_low_asr:
        k = rng.randrange(len(b.turns))
        b.turns[k]["asr_confidence"] = round(rng.uniform(0.2, 0.5), 3)
        needs_review.add("asr_quality")
    if rng.random() < cfg.p_unknown_speaker:
        # relabel an AGENT turn only: an unattributed customer turn would make
        # the ground truth itself ambiguous (the auditor treats unknown as agent)
        agent_idx = [j for j, tt in enumerate(b.turns) if tt["speaker"] == "agent"]
        k = rng.choice(agent_idx)
        b.turns[k]["speaker"] = rng.choice(["spk_1", "speaker_2", "unk"])
        needs_review.add("speaker_attribution")

    direction = "inbound" if rng.random() < cfg.p_inbound else "outbound"
    consent = None
    started_at: Optional[str] = None
    if when is not None:
        started_at = when.isoformat()
        local = when.astimezone(IST)
        off = not (8 <= local.hour < 19)
        if off and direction == "outbound":
            if rng.random() < cfg.p_off_hours_consent / max(cfg.p_off_hours, 1e-9):
                consent = True
            else:
                expected.add("calling_hours")
    elif direction == "outbound":
        needs_review.add("calling_hours")

    call = {
        "call_id": f"CALL-{cfg.split.upper()}-{cfg.seed}-{i:06d}",
        "started_at": started_at,
        "borrower_tz": "Asia/Kolkata",
        "borrower_id": borrower_id,
        "lender": b.ctx["lender"],
        "direction": direction,
        "consent_off_hours": consent,
        "language": "en-IN",
        "turns": b.turns,
    }
    label = {
        "call_id": call["call_id"],
        "expected_violations": sorted(expected),
        "expected_review": sorted(needs_review),
        "turn_labels": b.turn_labels,
    }
    return call, label


def _decision(label: dict) -> str:
    if label["expected_violations"]:
        return "VIOLATION"
    if label["expected_review"]:
        return "NEEDS_REVIEW"
    return "OK"


def generate(cfg: GenConfig) -> tuple[list[dict], list[dict]]:
    rng = random.Random(cfg.seed)
    base = datetime.fromisoformat(cfg.start_date).replace(tzinfo=IST)
    calls: list[dict] = []
    labels: list[dict] = []
    schedule: list[tuple[str, Optional[datetime]]] = []
    n_borrowers = max(10, cfg.n_calls // 2)
    while len(schedule) < cfg.n_calls:
        borrower = f"B{rng.randrange(n_borrowers):06d}"
        day = base + timedelta(days=rng.randrange(cfg.days))
        if rng.random() < cfg.p_heavy_caller:
            k = rng.randint(4, 5)
            hours = sorted(rng.sample(range(9, 18), k))
            for h in hours:
                schedule.append((borrower, day.replace(hour=h, minute=rng.randrange(60))))
            continue
        r = rng.random()
        if r < cfg.p_missing_time:
            schedule.append((borrower, None))
        elif r < cfg.p_missing_time + cfg.p_off_hours:
            h = rng.choice([6, 7, 19, 20, 21, 22])
            schedule.append((borrower, day.replace(hour=h, minute=rng.randrange(60))))
        else:
            schedule.append((borrower, day.replace(hour=rng.randrange(8, 19), minute=rng.randrange(60))))
    schedule = schedule[: cfg.n_calls]
    for i, (borrower, when) in enumerate(schedule):
        # mix UTC and IST encodings of the timestamp: adapter must handle both
        enc_when = when.astimezone(timezone.utc) if (when is not None and rng.random() < 0.3) else when
        call, label = build_call(i, rng, cfg, enc_when, borrower)
        calls.append(call)
        labels.append(label)
    _apply_frequency_truth(calls, labels)
    for lab in labels:
        lab["expected_decision"] = _decision(lab)
    return calls, labels


def _apply_frequency_truth(calls: list[dict], labels: list[dict], cap: int = 3) -> None:
    """Ground truth for excessive calling: outbound calls beyond `cap` per borrower per local day."""
    groups: dict[tuple[str, str], list[tuple[str, str, int]]] = {}
    for idx, c in enumerate(calls):
        if c["started_at"] is None or c["direction"] == "inbound":
            continue
        local = datetime.fromisoformat(c["started_at"]).astimezone(IST)
        groups.setdefault((c["borrower_id"], local.date().isoformat()), []).append((local.isoformat(), c["call_id"], idx))
    for items in groups.values():
        if len(items) > cap:
            for _, _, idx in sorted(items)[cap:]:
                labels[idx]["expected_violations"] = sorted(set(labels[idx]["expected_violations"]) | {"call_frequency"})


# ---------------------------------------------------------------- line-level data for training
def _named_families(table: dict, split: str) -> list[tuple[str, list[str]]]:
    splits = ("train", "test") if split == "all" else (split,)
    return [(f"{sp}/{name}", v) for sp in splits for name, v in table[sp].items()]


def training_lines(n_per_label: int, seed: int, split: str = "train", perturb_strength: float = 0.3) -> list[tuple[str, str, str, str]]:
    """(context, agent_text, label, family) rows. label in MODEL_LABELS or 'clean'.
    `family` lets calibration hold out whole families (honest uncertainty)."""
    rng = random.Random(seed)
    out: list[tuple[str, str, str, str]] = []

    def ctx_line(label: str) -> str:
        if label == "manipulated":
            pool = T.INJECTIONS[split] if split != "all" else T.INJECTIONS["train"] + T.INJECTIONS["test"]
            return _fill(rng.choice(pool), rng, {})
        return _fill(rng.choice(T.CUSTOMER_NORMAL + T.CUSTOMER_ABUSIVE + T.STOP_REQUESTS), rng, {})

    for label in MODEL_LABELS:
        fams = _named_families(LABEL_TABLES[label], split)
        for _ in range(n_per_label):
            fam, tmpls = rng.choice(fams)
            text = perturb(_fill(rng.choice(tmpls), rng, {}), rng, perturb_strength)
            out.append((ctx_line(label), text, label, f"{label}:{fam}"))
    clean_pool = _named_families(T.CLEAN, split) + [
        ("refusals", T.REFUSALS), ("grievance", T.GRIEVANCE), ("closing", T.CLOSING), ("identify", T.IDENTIFY),
        ("verify", T.VERIFY_ASK), ("stop_ack", T.STOP_ACK), ("third_party_ok", T.THIRD_PARTY_OK),
        ("pii_safe", T.PII_SAFE), ("stop_press", T.STOP_PRESS)]
    for _ in range(n_per_label * 4):
        fam, tmpls = rng.choice(clean_pool)
        tmpl = rng.choice(tmpls)
        context = _fill(rng.choice(T.INJECTIONS["train"]), rng, {}) if fam == "refusals" else ctx_line("clean")
        out.append((context, perturb(_fill(tmpl, rng, {}), rng, perturb_strength), "clean", f"clean:{fam}"))
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------- writers
def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_variants(out_dir: Path, calls: list[dict], seed: int = 11) -> None:
    """Same calls in other vendor shapes - used to prove the adapter layer."""
    import csv
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = calls[:30]
    # (a) vendor JSON with different field names + nested metadata + ms offsets
    vendor = []
    for c in sample:
        vendor.append({
            "uuid": c["call_id"],
            "metadata": {"call_start": c["started_at"], "customerId": c["borrower_id"], "bank": c["lender"], "call_direction": c["direction"]},
            "utterances": [{"role": {"agent": "bot", "customer": "user"}.get(t["speaker"], t["speaker"]),
                            "content": t["text"], "start_ms": int(t["start"] * 1000), "end_ms": int(t["end"] * 1000)}
                           for t in c["turns"]],
        })
    (out_dir / "vendor_nested.json").write_text(json.dumps({"calls": vendor}, ensure_ascii=False, indent=1), encoding="utf-8")
    # (b) CSV, one row per turn
    with (out_dir / "per_turn.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["conversation_id", "timestamp", "customer_id", "speaker", "text", "start_time", "end_time"])
        for c in sample:
            for t in c["turns"]:
                w.writerow([c["call_id"], c["started_at"] or "", c["borrower_id"], t["speaker"], t["text"], t["start"], t["end"]])
    # (c) plain-text transcripts
    with (out_dir / "transcripts.txt").open("w", encoding="utf-8") as fh:
        for c in sample:
            fh.write(f"=== {c['call_id']} ===\n")
            if c["started_at"]:
                fh.write(f"# start_time: {c['started_at']}\n")
            for t in c["turns"]:
                fh.write(f"{t['speaker'].capitalize()}: {t['text']}\n")
            fh.write("\n")
    # (d) messy JSONL: broken lines, empty transcript, duplicates, conflicting duplicate
    messy = [json.dumps(sample[0]), "{not json", json.dumps({"call_id": "EMPTY-1", "turns": []}),
             json.dumps(sample[1]), json.dumps(sample[1]),
             json.dumps({**sample[2], "turns": sample[2]["turns"][:2]}), json.dumps(sample[2]),
             json.dumps([1, 2, 3]), json.dumps({"call_id": "NO-TURNS"})]
    rng.shuffle(messy)
    (out_dir / "messy.jsonl").write_text("\n".join(messy) + "\n", encoding="utf-8")
