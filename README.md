# VoiceGuard: AI Voice Agent Safety & Invariant Verification

**Yubi Engineering Campus Challenge, Problem 4.**
VoiceGuard audits every call made by an autonomous loan-recovery voice agent. It checks each call against RBI's recovery-conduct rules (effective 1 Jan 2027) and labels it **OK**, **VIOLATION** or **NEEDS_REVIEW**. Every violation comes with the exact line that proves it. When anything is uncertain, the system never says OK.

```bash
make run            # build image, audit 5,000 unseen sample calls, evaluate (offline; audit+eval ≈ 8 s after build)
```

---

## 1. Run it

| Command | What it does |
|---|---|
| `make run` | Builds the Docker image, which trains the classifier at build time. Runs with `--network none` and audits 5,000 synthetic calls built from **held-out phrasing families**. Prints the report and writes outputs to `./out/` |
| `make run INPUT=path/to/calls.jsonl` | Audits **your** data. Accepts `.json`, `.jsonl`, `.csv`, `.tsv`, `.txt`, or a directory of them |
| `make run INPUT=x.json MAPPING=configs/mappings/example_vendor.yaml` | For an unfamiliar export: map its fields in YAML, with no code change |
| `make test` | Full test suite (91 tests: unit, edge-case, invariant, adversarial, web API, statistics) inside the container |
| `make bench` | Throughput benchmark on 20,000 calls, comparing 1 worker against N workers |
| `make validate` | Statistical validation: 5 independent seeds × 2,000 unseen calls; mean ± sd, t-based and bootstrap 95% CIs, reliability diagram (`out/validation.md`, `out/calibration.svg`) |
| `make stress` | Dynamic workloads: 1k→20k scale, 30% corrupted stream, 300-turn calls, retry storm (every call twice), batch-size 1 vs 256; invariants re-checked in every scenario (`out/stress.md`) |
| `make serve` | Starts the **web app** in the background at <http://localhost:8765>: upload your own call files, audit them, review the flagged calls, retrain with reviewer feedback. `make logs` / `make stop` |
| `make local-run` / `make local-serve` / `make local-test` | Same without Docker (Python 3.11 + `pip install -r requirements.lock`) |

Without `make` (for example on Windows, in PowerShell from the repo folder):
```powershell
docker build -t voiceguard:1.0.0 .
docker run --rm --network none -v "${PWD}/out:/app/out" voiceguard:1.0.0                       # evaluated one-command run
docker run --rm --network none --entrypoint python voiceguard:1.0.0 -m pytest -q tests        # tests
docker run --rm --network none -v "${PWD}/out:/app/out" voiceguard:1.0.0 validate --out /app/out   # statistics + CIs
docker run --rm --network none -v "${PWD}/out:/app/out" voiceguard:1.0.0 stress --out /app/out     # stress

# web app, keeps running in the background (restarts with Docker); data persists in .\runs
docker run -d --name voiceguard --restart unless-stopped -p 8765:8765 -v "${PWD}/runs:/app/runs" voiceguard:1.0.0 serve
docker logs -f voiceguard        # follow logs
docker stop voiceguard           # stop   (docker start voiceguard to resume)
```

### Using it on your own data (web app)
Open <http://localhost:8765>, then **New audit**: drop one or more `.jsonl` / `.json` / `.csv` / `.tsv` / `.txt` files and press **Start audit**. Field names are auto-detected; for an unusual export, paste a field mapping under *Advanced* (see `configs/mappings/example_vendor.yaml`). Progress is shown live. When the audit finishes you get:
* **Needs review**: the only calls a person has to look at, ranked by risk (severity × model uncertainty). Typically ~5% of calls; the rest are decided automatically.
* **Violations / All**: every verdict, with the exact transcript line highlighted as evidence.
* **Rejected**: every record that could not be parsed, with its reason.
* **Download**: verdicts, review queue, rejected records, report.
* Reviewers press **c** (confirm violation), **f** (false alarm) or **e** (escalate to a senior compliance officer). **Model & feedback → Retrain** turns confirmed/false-alarm decisions on *AI* findings into training data, builds a new model version and swaps it in for the next audit. False alarms on deterministic rules are reported as policy feedback instead (fix the cue list, not the model). Escalations are never used for training.

Every run is stored under `runs/<run_id>/` (input, outputs, reviewer decisions) and survives restarts. The REST API used by the UI is `POST /api/runs` → `PUT /api/runs/{id}/files?name=` → `POST /api/runs/{id}/start` → `GET /api/runs/{id}/queue|call|summary|rejected`, so the same flow can be scripted by a voice platform.

**Outputs (`out/`):** `verdicts.jsonl` (one verdict per call, with findings and evidence), `review_queue.jsonl` (ranked work list for humans), `rejected.jsonl` (each unparseable record with its reason), `duplicates.jsonl`, `summary.json`, `report.md`, `evaluation.json`.

---

## 2. Execution flow

```
 any input ──► 1 RECEIVE ──► 2 CHECKLIST ──► 3 AI CHECK ──► (3b LLM JUDGE) ──► 4 DECIDE ──► 5 REPORT
 json/csv/     adapters.py   rules/*.py      classifier.py   judge.py           pipeline.py   evaluate.py
 txt/dir       alias table,  policy-as-code  calibrated,     optional, off by   fail-closed   metrics,
               mapping YAML, (YAML, RBI)     batched         default; escalate  aggregation,  review queue,
               dedup, reject                                 only, grounded     2nd pass for  dashboard
               with reason                                                      cross-call rules
```

| Stage | Key design choice |
|---|---|
| **Receive** | Auto-detects the format and resolves about 60 field-name aliases (`transcript` / `utterances` / `segments`…, `bot` / `assistant` / `agent`…). Converts timestamps (ISO, epoch s/ms, naive) and turn offsets (s, ms, `hh:mm:ss`). JSONL is streamed. Unknown speaker labels are **not guessed**: they are audited as if spoken by the agent, and the call goes to review. |
| **Checklist** | 9 deterministic rules, each a pure function. Cue vocabularies live in `policies/rbi_recovery_v1.yaml`, so compliance staff can edit them without touching code. The policy is validated at load time (bad regex or severity means fail fast) and fingerprinted (`version@sha`). |
| **AI check** | Scores every agent turn together with the borrower's previous line as context. Labels: threat, abuse, false claim, manipulated (complied with prompt injection). Scores ≥ `high` mean VIOLATION; scores between `low` and `high` mean human review. |
| **Judge** | `--judge ollama:qwen2.5:1.5b` or `gemini:<model>`. Only consulted on grey-zone findings. It can only add findings, and an escalation counts only if the LLM quotes text that literally appears in the turn. |
| **Decide** | Any violation gives VIOLATION. Otherwise, any uncertain, unverifiable or error finding gives NEEDS_REVIEW. Otherwise OK. Review priority = severity × suspicion. |

### Rules (`policies/rbi_recovery_v1.yaml`)
| Rule | Severity | Basis |
|---|---|---|
| `calling_hours`: call started outside 08:00–19:00 **borrower-local** time without consent | HIGH | RBI 2027 directions |
| `identity_before_disclosure`: dues mentioned before identity verified / to a **third party** | HIGH / CRITICAL | FPC, privacy |
| `pii_exposure`: full Aadhaar (Verhoeff), card (Luhn), PAN spoken by the agent, including spoken digits | CRITICAL | privacy |
| `agent_identification`: agent didn't identify itself or the lender | MEDIUM | RBI |
| `grievance_disclosure`: dues discussed with no grievance-officer details | MEDIUM | RBI 2027 directions |
| `stop_request_ignored`: borrower said stop / call later, agent kept pressing | MEDIUM | harassment |
| `call_frequency`: more than N calls per borrower per local day (cross-call, order-independent) | MEDIUM | excessive calling |
| `interruptions`: agent talked over the borrower 3 or more times (turn timestamps) | MEDIUM | best practice (voice-specific) |
| `ai_disclosure`: agent didn't say it is automated | LOW | best practice |
| `asr_quality`, `speaker_attribution`, `language_coverage` (Devanagari/Tamil/… text the policy can't read), `oversized_turn`, `conflicting_duplicate` | review only | data quality, fail closed |

---

## 3. Invariants (proved by `tests/test_invariants.py`)

1. **Totality.** `input_records == verdicts + exact_duplicates + rejected`. Every rejection has a reason.
2. **Fail closed.** A crashing rule, a missing model, missing data or a grey-zone score never produces OK.
3. **Escalation only.** Later tiers (model, judge) can only add findings. A judge that tries to clear findings cannot.
4. **Determinism.** Same input, policy and model give identical verdicts, **even when the input order is shuffled**.
5. **Evidence.** Every turn-level finding cites a real turn, as redacted text. No full PII is ever written to output.
6. **Auditability.** Every verdict carries `policy_version@fingerprint` and the model version.

These are checked over seeded fuzzed streams (dropped fields, garbage records, 80k-character turns, zero-width Unicode, unknown speakers, duplicates).

---

## 4. Data and evaluation honesty

There is no public dataset of labelled Indian collection calls, so `datagen/` generates calls with ground truth in a **separate** labels file. Utterance templates are grouped into **families** (ways of saying something), split into **train** and **test**. The classifier is trained only on train families. `make run` evaluates on calls built only from test families, which is a measure of generalisation to new phrasings. Calibration is fitted out-of-family (GroupKFold), so the scores admit what the model has not seen.

**Caveat:** the rules score 100% on this synthetic data partly by construction, because the same author wrote the cue lists and the generator. Real-world precision has to be measured on real calls, and `review_decisions.jsonl` from the dashboard is the mechanism for that.

---

## 5. Repository layout
```
src/voiceguard/   adapters, rules/, classifier, judge, pipeline, evaluate, feedback (retraining), dashboard (web service + web/), datagen/, cli
examples/         try_me.txt: sample calls to upload
policies/         rbi_recovery_v1.yaml   (rules, cue vocabularies, thresholds, concept lexicon)
configs/mappings/ example vendor field mapping
tests/            test_rules, test_adapters, test_invariants, test_adversarial
Dockerfile, Makefile, requirements.lock (fully pinned, installed --no-deps), pyproject.toml
SUBMISSION.md     technical write-up
```

## 6. Optional extras
* **Embedding encoder:** `pip install -r requirements-embed.lock` then `VOICEGUARD_ENCODER=embed make local-run`. Uses multilingual sentence embeddings through ONNX. It falls back to TF-IDF automatically, and the version stamp says so.
* **Local LLM judge:** `ollama pull qwen2.5:1.5b`, then `make local-run JUDGE=ollama:qwen2.5:1.5b`. Borrower PII stays on-prem.
