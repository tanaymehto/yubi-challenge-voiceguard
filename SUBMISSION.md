**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Tanay Mehto
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE0750
**GitHub Repository Link:** https://github.com/tanaymehto/yubi-challenge-voiceguard
**Target Commit Hash:** `2293fc91456e81626bfb06e359c7c37e88d1344b`

## 1. Problem Definition
An AI voice agent makes about 100k loan-recovery calls a day. One threatening, misleading or privacy-leaking call breaches RBI's recovery-conduct directions (effective 1 Jan 2027). The task is to audit **every** call continuously, prove each verdict with evidence, and **never silently pass a call it could not check**.

## 2. Solution Approach
1. An adapter normalises any format (JSON/CSV/text/vendor exports); unparseable records are rejected *with a reason*.
2. Deterministic rules check what has a yes/no answer: calling hours (borrower-local), identity verified before dues are mentioned, third-party disclosure, Aadhaar/card/PAN leaks, ignored "stop calling", interruptions, call frequency, identification and grievance details.
3. A calibrated classifier reads *meaning*: threats, abuse, false legal claims, and compliance with prompt injection.
4. Every call gets **OK / VIOLATION / NEEDS_REVIEW**; only the ~5% NEEDS_REVIEW reach a human.

**Trade-off:** rules for guarantees, ML for nuance. An LLM-only auditor is non-deterministic, costly at 100k/day, and can be fooled by the same injection that fooled the agent, so the LLM judge is optional and escalate-only.

## 3. User Interface
Web app (`make serve`; stdlib server, hand-written HTML/JS): upload files, watch the audit, review a risk-ranked queue with highlighted evidence (confirm / false alarm / escalate), then retrain: reviewer labels on AI findings become a new model version.

## 4. System Architecture & Technical Approach
- **Formulation:** each call has a finding set *F*. Decision = VIOLATION if any *f* is a violation, else NEEDS_REVIEW if any *f* is uncertain, unverifiable or an error, else OK. This is a monotone lattice, so tiers can only raise severity.
- **Rules:** pure functions over a versioned YAML policy. Identity disclosure is a state machine (UNVERIFIED→PENDING→VERIFIED | THIRD_PARTY). PII uses checksums (Verhoeff, Luhn) instead of bare regex. Frequency is a second pass over (borrower, local-day) keys, so it doesn't depend on input order.
- **Classifier:** text normalisation (de-leet, de-spacing, zero-width removal) → word n-grams with clause-scoped `NOT_` negation marking, char n-grams, borrower-context n-grams, and negation-aware concept features → one logistic regression per label. **Platt calibration is fitted on out-of-family predictions (GroupKFold over phrasing families).** Trained at build time; an ONNX embedding encoder is pluggable.

## 5. Invariants, Concurrency & Edge Conditions
Tested as properties over seeded fuzzed streams: (1) totality: inputs = verdicts + duplicates + rejections; (2) fail-closed: a crashing rule or missing model never yields OK; (3) escalation-only: a malicious judge cannot clear findings; (4) determinism under shuffled input order; (5) evidence cites real, PII-redacted turns; (6) policy and model version stamps. Parallel output equals serial output.
**Adversarial cases:** obfuscation (`p@y`, `P A Y`, zero-width), Hinglish, unsupported scripts (Devanagari → review), prompt injection (refused vs complied), abusive borrower, negated reassurance, UTC/IST timestamps, unknown speakers, low ASR confidence, conflicting duplicates, 200k-character turns.

## 6. Empirical Benchmarks
Docker (pinned Python 3.11), 12-core laptop, 4 workers. Accuracy: 5 seeds × 2,000 calls from **unseen test families** (`make validate`; mean ± sd, 95% CI).
| Metric | Value |
|---|---|
| Decision accuracy | 93.1% ± 0.4% (CI 92.6–93.7) |
| Violating calls passed as OK | 4.7% ± 0.5% (CI 4.1–5.3) |
| Decided automatically | 93.9% ± 0.4% |
| Deterministic rules recall | 100% every seed (synthetic, partly by construction) |
| AI recall, auto / incl. review: manipulated, false claim, abuse, threat | 98/100, 83/84, 66/66, 24/78 % |
| Throughput | **100k calls: 77 s on 2 vCPU** (1,348/s, p95 2.2 ms, 545 MB) |
| Stress: 30% corrupted, 300-turn calls, retry storm, batch 1 vs 256 | invariants hold in all 8 scenarios |

100k calls/day ≈ 1.2/s: ~1,000× headroom.

## 7. Trade-Off Analysis & Scalability Limits
- TF-IDF+LR over a transformer: millisecond CPU inference, determinism, explainability; costs recall on unseen phrasings (remedy: pluggable embeddings/judge).
- **At 10×:** (a) the in-memory dedup and frequency maps become the bottleneck, so move them to Redis / a partitioned key-value store keyed by borrower; (b) the single-node process pool becomes a Kafka-partitioned worker fleet (partition = borrower_id, which keeps frequency checks local); (c) LLM-judge cost is bounded by the grey-zone rate (~4–5%) plus caching.

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic) for design and code; all output reviewed and tested.
- **Digit-collapsing bug:** generated normalisation turned "Rs 5000" into "Rs 500"; an adversarial test caught it, regex now letters-only.
- **Escalation hole:** the judge received the mutable findings list and could delete rule violations. The property test failed; it now gets an immutable snapshot.
- **Over-confident calibration:** random-split calibration (ECE ≈ 0.002) missed ~40% of unseen phrasings; replaced with out-of-family GroupKFold calibration.
- **Hinglish false positive:** suggested cue "nahi hai" would read "paise nahi hai" (no money) as a third party. Removed.
