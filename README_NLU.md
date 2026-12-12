# SANAD NLU: Intent Routing for the Arabic Voice Assistant

Text-in, intent-out component of the SANAD assistant (ASR → **NLU** → backend → TTS).
It takes the transcript of one user utterance (Egyptian/Arabic) and returns a SANAD intent.
It does **not** extract slots (medication names, contact names, times) yet; that depends on the
database and is planned for the integration stage.

> **Status: frozen research prototype.** Numbers below are measured on public datasets with their
> original splits. Medication and appointment handling for Egyptian speech is **rule-based and not
> measured**, see [Limitations](#limitations).

## 1. Architecture

`nlu_router.route(text)` applies these steps in order and returns the first that fires:

| # | Step | Result |
|---|------|--------|
| 1 | Keyword rules (`route_command.py`): medication / appointment wording, exclusion lists, fuzzy create/delete verbs | `GET_MEDICATION_SCHEDULE`, `CREATE_MEDICATION_REMINDER`, `MANAGE_MEDICATION`, `GET_APPOINTMENTS` |
| 2 | Emergency gate, STRONG keywords (`sos_gate.py`) | `SOS` |
| 3 | Call-verb shortcut (call/ring verbs without appointment words): SOFT emergency words → confirm, else Kandil7 `call_contact` | `CONFIRM_SOS` / `CALL_CONTACT` |
| 4 | MASSIVE model: `calendar_query/set/remove`; single-word input or confidence < 0.5 → `UNCLEAR` | `GET_APPOINTMENTS`, `CREATE_APPOINTMENT`, `CANCEL_APPOINTMENT`, `UNCLEAR` |
| 5 | Kandil7 model says `emergency` and gate is SOFT | `CONFIRM_SOS` |
| 6 | Veto: MASSIVE label that almost never occurs for call/send/emergency commands (51 labels, derived from Kandil7 train+eval, threshold 2%) | `OUT_OF_SCOPE` |
| 7 | Kandil7 `emergency` with confidence ≥ 0.95 (no keywords) → `CONFIRM_SOS`; `call_contact` → `CALL_CONTACT`; `send_whatsapp`/`send_voice_message` → `SEND_MESSAGE` | |
| 8 | Anything else | `OUT_OF_SCOPE` |

Return value: `{"intent", "source", "detail", "conf"}`.

| Intent | Meaning | Produced by |
|--------|---------|-------------|
| `GET_MEDICATION_SCHEDULE` | ask about medication schedule | rules |
| `CREATE_MEDICATION_REMINDER` | medication + alarm word, or remind verb with explicit time | rules |
| `MANAGE_MEDICATION` | add/edit medication wording | rules |
| `GET_APPOINTMENTS` | list appointments | rules / MASSIVE `calendar_query` |
| `CREATE_APPOINTMENT` | book appointment | MASSIVE `calendar_set` |
| `CANCEL_APPOINTMENT` | cancel appointment | MASSIVE `calendar_remove` |
| `CALL_CONTACT` | call someone (backend resolves whether the name is the companion/doctor) | Kandil7 |
| `SEND_MESSAGE` | message someone | Kandil7 |
| `SOS` | strong emergency wording | gate |
| `CONFIRM_SOS` | possible emergency, the app must **ask the user to confirm** | gate + Kandil7 |
| `UNCLEAR` | low confidence, ask the user to repeat | MASSIVE |
| `OUT_OF_SCOPE` | not a SANAD command | veto / fallthrough |

Design principle: the NLU never triggers a sensitive action alone. Emergencies without strong
keywords and low-confidence commands go to a confirmation or repeat prompt.

## 2. Data

Original files are never edited, extended or merged. Each dataset is used alone with its original
splits and labels. The only change is **excluding exact-duplicate rows** through a separate index
(`data/derived/kandil7_dedup_index.json`, 0-based line numbers).

| Dataset | Used for | Size / splits | License |
|---------|----------|---------------|---------|
| Kandil7/egyptian-voice-commands | NLU (10 functions: call, message, alarm, emergency, ...) | 665 / 50 / 102 | MIT (per dataset card) |
| AmazonScience/massive, `ar-SA` | NLU (60 intents) | 11,514 / 2,033 / 2,974 | CC-BY-4.0 |

Dedup index: train −4, eval −30, test −16 (exact text match). One eval row is malformed in the
source and is skipped. Six texts have conflicting labels (`open_app` vs `device_control`) and are
kept as is.

## 3. Models

Both are `UBC-NLP/MARBERT` fine-tuned with a classification head (fp32, AdamW, linear warmup/decay,
hyperparameters fixed in advance, not tuned on test).

| Model | Epochs | LR | Batch | Max len | Saved at |
|-------|--------|----|-------|---------|----------|
| Kandil7 | 10 | 3e-5 | 16 | 32 | `models/kandil7_marbert` (seed 0) |
| MASSIVE | 8 | 3e-5 | 16 | 48 | `models/massive_marbert_e8` (seed 0) |

Eight epochs for MASSIVE were chosen on the validation set (macro-F1 +4 points over 3 epochs).

## 4. Results

### 4.1 Kandil7 model (test, 5 seeds, mean ± std)

| | n | Accuracy | Macro-F1 |
|---|---|----------|----------|
| TF-IDF + LogReg baseline, original test | 102 | 0.961 | 0.959 |
| **MARBERT, original test** | 102 | **0.976 ± 0.005** | 0.979 ± 0.005 |
| MARBERT, dedup test | 86 | 0.972 ± 0.006 | 0.970 ± 0.006 |

### 4.2 MASSIVE ar-SA model (3 seeds)

| Setting | Val acc | Val macro-F1 | **Test acc** | Test macro-F1 |
|---------|---------|--------------|--------------|---------------|
| 3 epochs | 0.835 ± 0.004 | 0.766 ± 0.005 | 0.827 ± 0.003 | 0.746 ± 0.003 |
| **8 epochs (used)** | 0.840 ± 0.001 | 0.809 ± 0.006 | **0.832 ± 0.002** | 0.797 ± 0.007 |

Not adopted: MARBERTv2 (val 0.833; 15 epochs 0.831; 2-model ensemble 0.838, all below the 0.848
pre-set bar) and weight-merging the two encoders (rejected under a pre-set rule: MASSIVE val ≥ 0.830
and Kandil7 eval ≥ 0.96; λ = 0.5 gave 0.791 / 0.898, λ = 0.75 gave 0.839 / 0.286). The
85% accuracy target for MASSIVE was **not reached**; validation plateaus around 0.83-0.84.

### 4.3 Whole router (one-shot test run, no tuning afterwards)

| Check | Result |
|-------|--------|
| MASSIVE test: `calendar_query` → `GET_APPOINTMENTS` | 96/126 = 76.2% |
| MASSIVE test: `calendar_set` → `CREATE_APPOINTMENT` | 153/209 = 73.2% |
| MASSIVE test: `calendar_remove` → `CANCEL_APPOINTMENT` | 47/67 = 70.1% |
| MASSIVE test: non-calendar sentences routed to a SANAD intent | 232/2,572 = 9.0% |
| Kandil7 test: router matches expected intent | 91/102 = 89.2% (dedup 76/86 = 88.4%) |

The gold-to-SANAD mapping is approximate (MASSIVE `calendar_*` is general scheduling, not doctor
appointments), so these are proxy numbers, not task accuracy.

### 4.4 Confidence threshold on MASSIVE calendar intents (validation, n = 2,033, 280 calendar commands)

| Threshold | Accepted | Precision (exact intent) | Recall | Non-calendar false trigger |
|-----------|----------|--------------------------|--------|----------------------------|
| 0.50 (used) | 276 | 0.855 | 0.843 | 1.20% |
| 0.80 | 263 | 0.871 | 0.818 | 1.03% |
| 0.95 | 252 | 0.889 | 0.800 | 0.86% |

The pre-set target (precision ≥ 0.90 with recall ≥ 0.50) was **not met**. The main residual error is
confusion between query / create / cancel, which the app mitigates with confirm-before-action.

### 4.5 Emergency safety proxy (MASSIVE train+validation, 13,547 sentences, none are emergencies)

| Policy | Sentences triggering | Share |
|--------|----------------------|-------|
| Kandil7 model alone → SOS | 1,282 | 9.46% |
| A: STRONG keywords → SOS | 4 | 0.03% |
| A+B: + model `emergency` with SOFT keywords → confirm | 10 | 0.07% |
| A+B+C (used): + model `emergency`, no keywords, conf ≥ 0.95 → confirm | 448 | 3.31% |

Keyword lists were written after reading examples from these same splits, so these figures are
optimistic. The gate catches 45/50 Kandil7 train+eval emergency utterances (same caveat).

## 5. Evaluation protocol

- Hyperparameters, thresholds (0.5, 0.95, veto 2%) and acceptance rules were fixed before measuring.
- Decisions used validation/eval splits. The router was run on both test sets **once**
  (`eval_router_test.py --yes`, refuses to run twice); no changes were made based on it.
- Caveats: the Kandil7 test rows were seen during inspection; MASSIVE test accuracy was printed during
  training runs (selection was still done on validation); 30 of 50 Kandil7 eval rows also occur in train;
  8% of MASSIVE test texts occur in train.

## Limitations

1. **No public Egyptian dataset for medication, appointments or companion commands.** Medication and
   appointment rules are not trained and not measured on real data. Appointments also rely on a Saudi-dialect,
   general-calendar dataset.
2. **Always answers with a known label.** Both models have no "unknown" class and their confidence is unreliable
   (e.g. a non-emergency phrase got emergency confidence 0.86). Veto, `UNCLEAR` and confirmation steps reduce
   but do not remove this.
3. **Emergency recall is unmeasured on real Egyptian speech.** Known miss: "حد داخل الشقة" was vetoed to
   `OUT_OF_SCOPE` in the test run.
4. **Kandil7 is small and template-like** (short commands, repeated patterns, conflicting labels, some
   `contact_family` rows labeled as emergency). Its dataset card lists `READ_MESSAGES`, which the data does not contain.
5. **No slot extraction.** Medication/contact names and times are not parsed. "ضيف دوا X" is only recognised
   at intent level (`MANAGE_MEDICATION`).
6. **No end-to-end ASR → NLU evaluation** and no elderly speakers in any data. ASR errors propagate; only
   fuzzy matching of a few verbs is handled.
7. Hyperparameters were not searched extensively; the MASSIVE ceiling (~0.84 val) looks label-ambiguity-bound.

## Run it

Environment used: Windows, NVIDIA Quadro M2000M (4 GB), torch 2.14.0+cu126 (last wheel with Maxwell support), transformers.
On Windows, set `HF_DEACTIVATE_ASYNC_LOAD=1` and `DISABLE_SAFETENSORS_CONVERSION=1` (the scripts do this) to avoid a native crash
while loading weights.

```text
sanad_ai/
  raw/            original datasets (read-only, not in git)
  models/         fine-tuned models (not in git)
  data/derived/   reports, dedup index, veto labels (not in git)
  scripts/        everything below
```

```powershell
python -X utf8 scripts/make_dedup_index_kandil7.py     # dedup index (no files modified)
python -X utf8 scripts/train_save_kandil7.py           # Kandil7 model, seed 0
python -X utf8 scripts/finetune_massive_v2.py --epochs 8 --seeds 3 --tag e8   # MASSIVE (saves seed 0)
python -X utf8 scripts/make_veto.py                    # veto labels from Kandil7 train+eval
python -X utf8 scripts/try_nlu.py                      # interactive test
python -X utf8 scripts/eval_router.py                  # validation/eval proxy check
python -X utf8 scripts/selective_massive.py            # threshold table (validation)
python -X utf8 scripts/eval_router_test.py --yes       # ONE-SHOT test; refuses if already run
```

```python
from nlu_router import route
route("اتصل بالمرافق")   # {'intent': 'CALL_CONTACT', 'source': 'kandil7', ...}
```

Verified demo outputs (manual, not metrics): `فكرني بالدواء` → `GET_MEDICATION_SCHEDULE` (rule),
`عندي دكتور النهارده؟` → `GET_APPOINTMENTS` (rule), `اتصل بالمرافق` → `CALL_CONTACT`, `الحقني` → `SOS`,
`عايز احجز عند الدكتور` → `CREATE_APPOINTMENT`, `ألغي موعدي عند الدكتور` → `CANCEL_APPOINTMENT`,
`افتح اليوتيوب` → `OUT_OF_SCOPE`, `أنا تعبان` → `CONFIRM_SOS`.

## Next steps

- Connect the database: entity resolver (fuzzy-match medication and contact names for the logged-in user only),
  slot extraction, confirmation read-back by TTS before any create/modify action.
- Build a small consented in-domain evaluation set (medication, appointments, companion) with the supervisor.
- Measure the full ASR → NLU chain; consider a larger encoder; fix the emergency veto miss and re-evaluate on fresh data.