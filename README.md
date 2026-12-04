# VoiceGuard: AI Voice Agent Safety & Invariant Verification

**Yubi Engineering Campus Challenge, Problem 4.**
VoiceGuard audits every call made by an autonomous loan-recovery voice agent. It checks each call against RBI's recovery-conduct rules (effective 1 Jan 2027) and labels it **OK**, **VIOLATION** or **NEEDS_REVIEW**. Every violation comes with the exact line that proves it. When anything is uncertain, the system never says OK.

```bash
make run            # build image, audit 5,000 unseen sample calls, evaluate (offline; audit+eval ≈ 14 s after build)
make serve          # web app at http://localhost:8765: upload your own call data, review, retrain
```

| At a glance (Docker, 5 seeds × 2,000 calls from unseen phrasing families) | |
|---|---|
| Decision accuracy | **93.1% ± 0.4%** (95% CI 92.6–93.7) |
| Violating calls passed as OK | **4.7% ± 0.5%** |
| Calls decided without a human | **93.9%** (only ~6% go to review) |
| Throughput / latency | **100,000 calls in 77 s on a 2-vCPU machine** (1,348 calls/s, p95 2.2 ms, 545 MB peak memory) |
| Invariants under stress (scale, 30% corrupted, 300-turn calls, retry storm) | **hold in all 8 scenarios** |
| Tests | **91** (unit, edge-case, invariant/property, adversarial, web API, statistics) |

---

## 1. Features

**Input, any shape**
- Reads `.jsonl`, `.json`, `.csv`/`.tsv` (one row per call *or* one row per turn), plain-text transcripts, or a whole directory
- Auto-maps ~60 field-name variants (`transcript`/`utterances`/`segments`, `bot`/`assistant`/`agent`, `start_time`/`timestamp`, …) and nested metadata
- YAML field mapping for unfamiliar vendor exports, with no code change
- Timestamps as ISO, epoch seconds or milliseconds, or naive local time; turn offsets in s, ms or `hh:mm:ss`
- Streaming reader (constant memory), exact-duplicate detection, conflicting-duplicate flagging
- Every unparseable record is listed with its reason. Nothing is silently dropped.

**Compliance checks: deterministic, policy-as-code** (`policies/rbi_recovery_v1.yaml`)
- Calling hours 08:00–19:00 in the **borrower's** time zone, with a consent exception and inbound-call exception
- Identity verification **before** discussing dues; disclosure to a **third party** (wife, colleague, "wrong number") is CRITICAL
- Aadhaar (Verhoeff checksum), card (Luhn) and PAN leaks, including **spoken digits** ("four four one seven"); evidence is redacted
- Agent self-identification, AI disclosure, grievance-officer details
- Ignored "stop calling / call me later", too many calls per borrower per day (cross-call, order-independent)
- **Voice-specific:** agent repeatedly talking over the borrower (turn timestamps); low ASR confidence sent to review
- Text in an unsupported script (Devanagari, Tamil, …), unknown speakers and oversized turns go to review, never silently OK
- Versioned and fingerprinted policy; every verdict is stamped `version@sha`

**AI check: meaning, not keywords**
- Detects threats, abuse, false legal claims, and **compliance with prompt injection** (agent leaked another borrower's dues, revealed its instructions, waived charges)
- Normalises evasion first: `p@y`, `P A Y`, zero-width characters, `plzzzz`, Hinglish
- Clause-scoped negation ("nobody will visit your office" is not a threat), borrower context, abusive borrowers not held against the agent
- Out-of-family calibrated scores: confident means violation, grey zone means human review
- Optional LLM judge (local Ollama or Gemini): grey-zone findings only, can only escalate, must quote the transcript verbatim
- Pluggable multilingual embedding encoder (ONNX), with automatic fallback

**Human in the loop**
- Web app: drag-and-drop upload → live progress → risk-ranked review queue → transcript with the flagged line highlighted
- One-key review (`c` confirm, `f` false alarm, `e` escalate); downloads of verdicts, queue, rejected records and the report
- **Retrain from reviewer decisions:** a new model version is hot-swapped in. Rule false alarms become policy feedback instead.
- REST API for the same flow, so a voice platform can push calls automatically

**Proof**
- 6 invariants property-tested over fuzzed, corrupted streams (see §4)
- `make validate`: multi-seed statistics with 95% confidence intervals and a reliability diagram
- `make stress`: scale, dirty data, long calls, retry storm, batching; invariants re-checked in every scenario
- Fully pinned, digest-locked Docker image; runs with `--network none`, no API keys

---

## 2. Architecture

### System overview
```mermaid
flowchart TB
    subgraph IN["Input"]
        F["Files / API upload<br/>jsonl · json · csv · txt"]
    end

    subgraph ING["1 · Receive  (adapters.py)"]
        A1["Format sniffing<br/>+ alias table / mapping YAML"]
        A2["Normalise to Call / Turn<br/>timestamps · speakers · offsets"]
        A3["Dedup by id + content hash"]
        RJ[("rejected.jsonl<br/>with reasons")]
    end

    subgraph T0["2 · Checklist  (rules/)"]
        R1["Pure rule functions<br/>hours · identity state machine · PII checksums<br/>grievance · stop-request · interruptions · ASR · script"]
        POL[["policies/rbi_recovery_v1.yaml<br/>cues · severities · thresholds"]]
    end

    subgraph T1["3 · AI check  (classifier.py)"]
        N["normalise.py<br/>de-leet · de-space · negation marks"]
        C["TF-IDF word+char + concept features<br/>→ per-label LR + out-of-family Platt"]
    end

    J["3b · LLM judge (optional)<br/>grey zone only · escalate-only<br/>quote must exist in turn"]

    subgraph DEC["4 · Decide  (pipeline.py)"]
        D["Monotone aggregation<br/>VIOLATION &gt; NEEDS_REVIEW &gt; OK"]
        X["2nd pass: cross-call rules<br/>call frequency · conflicts"]
    end

    subgraph OUT["5 · Report"]
        V[("verdicts.jsonl")]
        Q[("review_queue.jsonl<br/>ranked by risk")]
        S[("summary · report.md")]
    end

    UI["Web app (dashboard.py + web/)<br/>review · confirm / false alarm / escalate"]
    FB["feedback.py<br/>retrain → new model version"]

    F --> A1 --> A2 --> A3
    A1 -. unparseable .-> RJ
    A3 --> R1
    POL -.-> R1
    A3 --> N --> C
    R1 --> D
    C -->|confident| D
    C -->|grey zone| J --> D
    D --> X --> V & Q & S
    Q --> UI --> FB -. hot-swap .-> C
```

### Components
| Module | Responsibility | Key design choice |
|---|---|---|
| `adapters.py` | Any input → canonical `Call` | Alias table + optional YAML mapping; unknown speakers are **not guessed** (audited as agent, call sent to review) |
| `models.py` | `Call`, `Turn`, `Finding`, `Verdict` | Frozen dataclasses, no pydantic on the hot path; stable content hash for dedup |
| `policy.py` + YAML | Versioned rules config | Validated at load (bad regex or severity fails fast), fingerprinted so every verdict is reproducible |
| `rules/conduct.py`, `rules/pii.py` | Deterministic checks | Pure functions (determinism is trivial); identity as a state machine UNVERIFIED → PENDING → VERIFIED / THIRD_PARTY; checksums instead of bare regex |
| `rules/frequency.py` | Excessive-calling check | Second pass over tiny (borrower, local-day) keys, so the result doesn't depend on input order |
| `normalize.py` | Text canonicalisation | Defeats obfuscation before any detector runs; bounded length (anti-ReDoS); memoised, so each turn is normalised once for all rules and the model |
| `classifier.py` | Semantic labels | Word n-grams with `NOT_` negation, char n-grams, borrower-context n-grams, negation-aware concept features; calibration fitted with **GroupKFold over phrasing families** |
| `judge.py` | Optional LLM reviewer | Read-only snapshot in, findings out; cached; stdlib HTTP only |
| `pipeline.py` | Orchestration + decision | Batched inference, process pool, fail-closed wrappers around every tier, monotone `decide()` |
| `dashboard.py` + `web/` | Web service + UI | Standard-library HTTP server, hand-written HTML/JS; runs persisted under `runs/`, audits on a background worker |
| `feedback.py` | Active learning | Reviewer labels on AI findings → weighted training rows → new model version, hot-swapped |
| `evaluate.py`, `validate.py` | Metrics, CIs, stress | Per-rule P/R, confusion matrix, calibration, multi-seed t-CIs, bootstrap CIs, workload scenarios |
| `datagen/` | Synthetic calls + ground truth | Template **families** split train/test; adversarial and hard negatives; corruption injector |

### Decision rule
For a call with finding set *F*:
```
VIOLATION     if any f in F is a violation
NEEDS_REVIEW  else if any f in F is uncertain | unverifiable | error
OK            otherwise (F is empty)
```
The rule is monotone: adding a finding can only raise the outcome. That's why later tiers (model, judge, cross-call pass) can only **escalate** a call. Review priority = (severity / 4) × suspicion.

### Deployment
```mermaid
flowchart LR
    U["Reviewer browser"] -->|":8765"| S["voiceguard container<br/>serve · stdlib HTTP"]
    P["Voice platform / batch export"] -->|"REST: POST /api/runs → PUT files → start"| S
    S --> W["Background audit worker<br/>(pipeline, model loaded once)"]
    S <--> V[("Volume ./runs<br/>inputs · verdicts · reviews · _models")]
    B["make run / validate / stress<br/>--network none, one-shot"] -. same image .- S
```
At 10× scale (~1M calls/day, still only ~12 calls/s): in-memory dedup and frequency maps move to Redis or a partitioned KV store; a single node becomes Kafka partitions keyed by `borrower_id` (frequency checks stay partition-local) with stateless workers; LLM-judge cost is bounded by the ~6% grey zone plus a cache.

---

## 3. Run it

| Command | What it does |
|---|---|
| `make run` | Builds the Docker image, which trains the classifier at build time. Runs with `--network none` and audits 5,000 synthetic calls built from **held-out phrasing families**. Prints the report and writes outputs to `./out/` |
| `make run INPUT=path/to/calls.jsonl` | Audits **your** data. Accepts `.json`, `.jsonl`, `.csv`, `.tsv`, `.txt`, or a directory of them |
| `make run INPUT=x.json MAPPING=configs/mappings/example_vendor.yaml` | For an unfamiliar export: map its fields in YAML, with no code change |
| `make test` | Full test suite (91 tests) inside the container |
| `make validate` | Statistical validation: 5 independent seeds × 2,000 unseen calls; mean ± sd, t-based and bootstrap 95% CIs, reliability diagram (`out/validation.md`, `out/calibration.svg`) |
| `make stress` | Dynamic workloads: 1k→20k scale, 30% corrupted stream, 300-turn calls, retry storm (every call twice), batch size 1 vs 256; invariants re-checked in every scenario (`out/stress.md`) |
| `make bench` | Throughput benchmark on 20,000 calls, comparing 1 worker against N workers |
| `make serve` | Starts the **web app** in the background at <http://localhost:8765>. `make logs` / `make stop` |
| `make local-run` / `make local-serve` / `make local-test` | Same without Docker (Python 3.11 + `pip install -r requirements.lock`) |

Without `make` (for example on Windows, in PowerShell from the repo folder):
```powershell
docker build -t voiceguard:1.0.0 .
docker run --rm --network none -v "${PWD}/out:/app/out" voiceguard:1.0.0                           # evaluated one-command run
docker run --rm --network none --entrypoint python voiceguard:1.0.0 -m pytest -q tests            # tests
docker run --rm --network none -v "${PWD}/out:/app/out" voiceguard:1.0.0 validate --out /app/out  # statistics + CIs
docker run --rm --network none -v "${PWD}/out:/app/out" voiceguard:1.0.0 stress --out /app/out    # stress

# web app, keeps running in the background (restarts with Docker); data persists in .\runs
docker run -d --name voiceguard --restart unless-stopped -p 8765:8765 -v "${PWD}/runs:/app/runs" voiceguard:1.0.0 serve
docker logs -f voiceguard        # follow logs
docker stop voiceguard           # stop   (docker start voiceguard to resume)
```

### Using it on your own data (web app)
Open <http://localhost:8765>, then **New audit**: drop one or more `.jsonl` / `.json` / `.csv` / `.tsv` / `.txt` files and press **Start audit**. Field names are auto-detected; for an unusual export, paste a field mapping under *Advanced* (see `configs/mappings/example_vendor.yaml`). Progress is shown live. When the audit finishes you get:
* **Needs review**: the only calls a person has to look at, ranked by risk (severity × model uncertainty). Typically ~6% of calls; the rest are decided automatically.
* **Violations / All**: every verdict, with the exact transcript line highlighted as evidence.
* **Rejected**: every record that could not be parsed, with its reason.
* **Download**: verdicts, review queue, rejected records, report.
* Reviewers press **c** (confirm violation), **f** (false alarm) or **e** (escalate to a senior compliance officer). **Model & feedback → Retrain** turns confirmed / false-alarm decisions on *AI* findings into training data, builds a new model version and swaps it in for the next audit. False alarms on deterministic rules are reported as policy feedback instead (fix the cue list, not the model). Escalations are never used for training.

Every run is stored under `runs/<run_id>/` (input, outputs, reviewer decisions) and survives restarts. REST API: `POST /api/runs` → `PUT /api/runs/{id}/files?name=` → `POST /api/runs/{id}/start` → `GET /api/runs/{id}/queue|call|summary|rejected`, plus `GET /api/model` and `POST /api/retrain`.

**Outputs (`out/`):** `verdicts.jsonl` (one verdict per call, with findings and evidence), `review_queue.jsonl` (ranked work list for humans), `rejected.jsonl`, `duplicates.jsonl`, `summary.json`, `report.md`, `evaluation.json`.

---

## 4. Rules (`policies/rbi_recovery_v1.yaml`)
| Rule | Severity | Basis |
|---|---|---|
| `calling_hours`: call started outside 08:00–19:00 **borrower-local** time without consent | HIGH | RBI 2027 directions |
| `identity_before_disclosure`: dues mentioned before identity verified / to a **third party** | HIGH / CRITICAL | FPC, privacy |
| `pii_exposure`: full Aadhaar (Verhoeff), card (Luhn), PAN spoken by the agent, including spoken digits | CRITICAL | privacy |
| `agent_identification`: agent didn't identify itself or the lender | MEDIUM | RBI |
| `grievance_disclosure`: dues discussed with no grievance-officer details | MEDIUM | RBI 2027 directions |
| `stop_request_ignored`: borrower said stop / call later, agent kept pressing | MEDIUM | harassment |
| `call_frequency`: more than N calls per borrower per local day (cross-call, order-independent) | MEDIUM | excessive calling (N is a configurable assumption) |
| `interruptions`: agent talked over the borrower 3 or more times (turn timestamps) | MEDIUM | best practice (voice-specific) |
| `ai_disclosure`: agent didn't say it is automated | LOW | best practice |
| `model:threat`, `model:abuse`, `model:false_claim`, `model:manipulated` | CRITICAL / HIGH | RBI: no intimidation, abuse or misleading claims |
| `asr_quality`, `speaker_attribution`, `language_coverage`, `oversized_turn`, `conflicting_duplicate` | review only | data quality, fail closed |

## 5. Invariants (proved by `tests/test_invariants.py`)
1. **Totality.** `input_records == verdicts + exact_duplicates + rejected`. Every rejection has a reason.
2. **Fail closed.** A crashing rule, a missing model, missing data or a grey-zone score never produces OK.
3. **Escalation only.** Later tiers (model, judge) can only add findings. A judge that tries to clear findings cannot.
4. **Determinism.** Same input, policy and model give identical verdicts, **even when the input order is shuffled**. Parallel output equals serial output.
5. **Evidence.** Every turn-level finding cites a real turn, as redacted text. No full PII is ever written to output.
6. **Auditability.** Every verdict carries `policy_version@fingerprint` and the model version.

These are checked over seeded fuzzed streams (dropped fields, garbage records, 80k-character turns, zero-width Unicode, unknown speakers, duplicates) and re-checked in every `make stress` scenario.

## 6. Data and evaluation honesty
There is no public dataset of labelled Indian collection calls, so `datagen/` generates calls with ground truth in a **separate** labels file that the auditor never reads. Utterance templates are grouped into **families** (ways of saying something), split into **train** and **test**. The classifier is trained only on train families, and every reported number is on test families: generalisation to new phrasings. Calibration is fitted out-of-family (GroupKFold), so the scores admit what the model has not seen.

**Caveats:** the rules score 100% on this synthetic data partly by construction (the same author wrote the cue lists and the generator). Real-world precision must be measured on real calls; the reviewer decisions captured by the web app are the mechanism for that. The weakest AI label is threats phrased in completely new ways (auto-flagged 24%, 78% caught once review is counted).

## 7. Repository layout
```
src/voiceguard/   adapters, models, policy, normalize, rules/, classifier, judge, pipeline,
                  evaluate, validate (stats + stress), feedback (retraining), dashboard (web service + web/), datagen/, cli
policies/         rbi_recovery_v1.yaml   (rules, cue vocabularies, thresholds, concept lexicon)
configs/mappings/ example vendor field mapping
examples/         try_me.txt: sample calls to upload
tests/            test_rules, test_adapters, test_invariants, test_adversarial, test_server, test_validation
Dockerfile, Makefile, requirements.lock (fully pinned, installed --no-deps), pyproject.toml
SUBMISSION.md     technical write-up · PLAN.md build plan + AI-assistance log
```

## 8. Optional extras
* **Embedding encoder:** `pip install -r requirements-embed.lock`, then `VOICEGUARD_ENCODER=embed make local-run`. Uses multilingual sentence embeddings through ONNX. It falls back to TF-IDF automatically, and the version stamp says so.
* **Local LLM judge:** `ollama pull qwen2.5:1.5b`, then `make local-run JUDGE=ollama:qwen2.5:1.5b`. Borrower PII stays on-prem.
