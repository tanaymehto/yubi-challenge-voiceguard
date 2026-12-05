# Yubi Challenge — Problem 4: AI Voice Agent Safety & Invariant Verification

**Candidate:** Tanay Mehto (VIT) · **Hard deadline:** Sunday 6 Dec 2026, 5:00 PM IST
**Status (Fri ~02:45):** core + tests (80 passing) + docs + dashboard done. Remaining: Docker build test on laptop, digest pin, roll no., repo + SHA.
**Freeze target:** commit SHA locked by ~4:00 PM Sunday (1 h buffer)

## One-line pitch
A fail-closed audit system for AI voice-agent calls, aligned with RBI's recovery-conduct
directions (effective 1 Jan 2027). Code gives the hard guarantees, AI reads meaning,
and doubtful calls go to humans. It accepts any input format and is tested against
adversarial attacks on data it never trained on.

## Architecture (simple view)
```
Input (any format) → 1 RECEIVE (adapter, dedup) → 2 CHECKLIST (YAML rules)
  → 3 AI CHECK (embeddings + calibrated classifier) → 4 DECIDE (OK / VIOLATION / NEEDS_REVIEW)
  → 5 REPORT (evidence, metrics, prioritised review queue)
```
Golden rule: **when in doubt, NEEDS_REVIEW, never OK.**

## Hard constraints from the brief (check before every commit)
- [x] `make run` builds and runs end to end inside Docker, **no API keys, --network none** (verified on laptop: cold build 3m05s on slow link, run 14 s, tests 20 s)
- [x] All dependencies pinned (lockfile --no-deps + base image pinned by digest)
- [x] Repo layout: `README.md`, `SUBMISSION.md` (≤800 words, template), `Dockerfile`, `src/`, `tests/`
- [x] Invariant tests (property-based)
- [x] No hardcoding, no lookup tables of test answers; out-of-sample evaluation
- [x] `make run INPUT=<their file>` works on unseen formats (also via the web app upload)
- [x] AI-assistance audit log kept **while building** (see bottom)

## UI rule
**No Streamlit / Gradio-style frontends.** Any UI = FastAPI backend + hand-written
HTML/CSS/JS (clean, custom design). The UI is optional (P2).

## Invariants we guarantee
1. **Totality**: every ingested call gets exactly one verdict; every rejected record has a reason
2. **Fail closed**: a detector error, timeout or missing data gives NEEDS_REVIEW, never OK
3. **Escalation only**: a later tier can raise severity, never clear a rule violation
4. **Determinism**: same input + same policy version gives the same verdict
5. **Evidence**: every violation cites a real turn index or span in the transcript
6. **Auditability**: every verdict is stamped with the policy version

---

## Build order

### Phase 0 — Skeleton (Fri, ~1 h)
- [x] Repo structure, `pyproject.toml` + lockfile, `Makefile`, `Dockerfile`
- [x] `make run` stub prints "hello" from inside Docker (prove the pipe works first)

### Phase 1 — Data model + input adapter (Fri)
- [x] Canonical `Call` / `Turn` / `Verdict` models (pydantic)
- [x] Adapter: auto-detect JSON / JSONL / CSV / plain text ("Agent: …")
- [x] Field alias map + YAML field-mapping config for new formats
- [x] Speaker normalisation (agent/bot/AI/assistant vs customer/user/borrower)
- [x] Missing fields marked "unknown" (no crash); rejected-records report
- [x] Dedup: call_id + content hash; conflicting duplicate flagged
- [x] Streaming reader (constant memory)

### Phase 2 — Checklist rules, policy-as-code (Fri night / Sat morning)
- [x] `policies/rbi_recovery_v1.yaml`: id, severity, params, version
- [x] Calling hours 08:00–19:00 borrower-local, with consent exception
- [x] Agent self-identification + lender name within first N agent turns
- [x] Grievance officer details mentioned
- [x] Identity verified **before** any debt detail (state machine; prevents third-party disclosure)
- [x] Call frequency cap per borrower per day (stateful)
- [x] PII leaks: Aadhaar (Verhoeff), PAN, card (Luhn), phone
- [x] Ignored "stop calling" / "call later" requests
- [x] Voice: repeated agent interruptions (overlapping turn timestamps) — P1
- [x] Low ASR confidence → NEEDS_REVIEW — P1

### Phase 3 — Synthetic data generator (Sat morning)
- [x] Seeded generator with **template families** (train families ≠ test families)
- [x] Labels: threat, abuse, false_claim, privacy_leak, manipulated, clean
- [x] Hard negatives (polite-but-firm, borrower abuses agent, "not threatening you")
- [x] Adversarial: prompt injection, impersonation, obfuscation ("p@y"), Hinglish
- [x] Multi-format output (JSON / JSONL / CSV / txt) + messy records for adapter tests
- [ ] Optional: LLM-generated paraphrases generated **offline once**, reviewed, committed. *Not done: hand-written template families used instead*

### Phase 4 — AI check (Sat)
- [~] Multilingual sentence embeddings: implemented as optional encoder (`VOICEGUARD_ENCODER=embed`), **not benchmarked** (no network in build env); default is TF-IDF + concept features
- [x] Input = agent line + previous customer line; only agent lines scored
- [x] Logistic-regression head per label, calibrated (isotonic / Platt)
- [x] Thresholds: high → VIOLATION, low → OK, between → NEEDS_REVIEW
- [x] TF-IDF fallback if the embedding model fails to load (embed path itself untested here: no network)
- [x] Batched inference; model loaded once

### Phase 5 — Decide + report (Sat evening)
- [x] Aggregator enforcing invariants 1–6
- [x] Review queue: reason, evidence line, priority = severity × uncertainty
- [x] Outputs: `verdicts.jsonl`, `review_queue.jsonl`, `rejected.jsonl`, `report.md` / `metrics.json`

### Phase 6 — Tests (Sat night)
- [x] Unit tests per rule and adapter format
- [x] Property-based invariant tests (Hypothesis)
- [x] Adversarial suite + edge cases (empty call, only-customer turns, garbage, huge call)

### Phase 7 — Benchmarks + docs (Sun morning)
- [x] Precision/recall per label, critical-miss rate, calibration curve
- [x] In-distribution vs out-of-sample scores (honest gap)
- [x] Review-rate vs threshold trade-off curve (review budget)
- [x] Latency p50/p95/p99, calls/sec, cores used, machine spec
- [x] README (run commands, flow), SUBMISSION.md (≤800 words, all 8 sections)
- [x] 10× scale bottlenecks + remediation

### Phase 8 — Stretch (P2, only if time)
- [x] Optional LLM judge: `none` (default) / `local` (Ollama) / `api` (Gemini); must cite evidence
- [ ] Red-team script (LLM plays tricky borrowers). *Not built: adversarial cases are hand-written families instead*
- [x] Review dashboard: FastAPI + custom HTML/CSS/JS (**no Streamlit**)
- [x] Feedback loop: review decisions become training labels (`feedback.py`, web app Retrain, `voiceguard retrain`)

### Phase 9 — Freeze (Sun by 4 PM)
- [ ] Fresh clone, then `make run` on a clean machine, timed
- [ ] Record commit SHA; send name, roll no., problem id/title, repo URL, SHA to the coordinator

---

## Open items
- [ ] Ask the campus coordinator: will evaluation data be provided, and in what format?
- [x] RBI basis cited: recovery-conduct directions effective 1 Jan 2027 (calling window, recording, grievance officer, no intimidation)

## AI assistance audit log (fill as we go — mandatory section 8)
| When | Tool | What it got wrong | How it was caught / fixed |
|------|------|-------------------|---------------------------|
| Fri | Claude | Normalisation collapsed ANY repeated char: "Rs 5000" became "Rs 500" | Adversarial test failed; regex limited to letters |
| Fri | Claude | LLM judge got the mutable findings list, so it could delete rule violations (breaks escalation-only) | Property test `test_escalation_only` failed; judge now gets an immutable tuple |
| Fri | Claude | Random-split calibration: ECE 0.002 in-distribution but missed ~40% of unseen phrasings | OOS eval showed the gap; switched to GroupKFold-by-family calibration |
| Fri | Claude | Third-party cue "nahi hai" would read "paise nahi hai" (no money) as a wrong person | Design review; cue removed |
| Fri | Claude | Digit-run windowing for card detection would manufacture Luhn false positives (~10% pass rate) | Design review; windowing removed |
| Fri | Claude | Dockerfile never copied `examples/`, so a server test passed locally but failed in the container (FileNotFoundError) | Caught by running the suite inside Docker; added `COPY examples` |
| Fri | Claude | `agent_turns()` excluded unknown speakers, so identification false positives on diarisation errors | Evaluation per-rule FP inspection; unknown speakers now audited as agent |

## Performance log
- 100k-call batch on 2 vCPU: 137 s → 77 s after profiling (cProfile). Fixes: lru_cache on text normalisation (was ~3× per turn), memoised identity state machine (ran twice per call), record keys normalised once instead of per field lookup, ASCII fast path in language check. Equivalence check: verdicts on 5,000 calls byte-identical before/after.
