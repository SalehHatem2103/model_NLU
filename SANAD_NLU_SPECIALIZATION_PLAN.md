# SANAD NLU Models Specialization Plan

**Project:** SANAD — Medical-only healthcare assistant for elderly Arabic speakers
**Date:** 2026-12-11
**Status:** Phase 5 — Implementation Plan (pending user approval to proceed)

---

## 1. Context

SANAD is a medical-only healthcare assistant for elderly Arabic speakers (patients, doctors, family/caregivers). It currently uses two frozen MARBERT-based intent classification models:

- **Model A (Kandil7):** Egyptian Arabic dialect, 10 intents, MARBERT base, at `models/kandil7_marbert`
- **Model B (MASSIVE):** Modern Standard Arabic (ar-SA locale), 60 intents, MARBERTv2, at `models/massive_marbert_e8`

Both models are fine-tuned on general voice command datasets. The goal of this plan is to specialize each model exclusively for healthcare tasks:

- **Model A (Kandil7) → Communication & Emergency:** 4 labels — CALL_CONTACT, SEND_MESSAGE, SOS, CONFIRM_SOS
- **Model B (MASSIVE) → Medication & Appointments:** 7 labels — GET_MEDICATIONS, GET_MEDICATION_SCHEDULE, CREATE_MEDICATION_REMINDER, UPDATE_MEDICATION_STATUS, GET_APPOINTMENTS, CREATE_APPOINTMENT, CANCEL_APPOINTMENT

**Strict restrictions (from user):**
- Do NOT fine-tune or train any model yet
- Do NOT create or modify final training datasets yet
- Do NOT modify the existing Router (`scripts/nlu_router.py`)
- Do NOT overwrite original checkpoints
- Do NOT delete existing data or results
- Do NOT begin implementation beyond the approved evaluation-script metric correction

This plan describes the complete process. Execution requires separate approval.

---

## 2. Phase 1 — Preserve Existing Models (VERIFIED COMPLETE)

### 2.1 Model Inventory

| Model | Path | Architecture | Labels | Params | Status |
|-------|------|-------------|--------|--------|--------|
| Kandil7 | `models/kandil7_marbert/` | BertForSequenceClassification (MARBERT) | 10 | 162,849,034 | ✅ Intact, inference verified |
| MASSIVE e8 | `models/massive_marbert_e8/` | BertForSequenceClassification (MARBERTv2) | 60 | 162,887,484 | ✅ Intact, inference verified |
| MASSIVE v2e8 | `models/massive_marbert_v2e8/` | BertForSequenceClassification (MARBERTv2) | 60 | 162,887,484 | ✅ Present, not yet inference-tested |
| MASSIVE Exp B | `models/massive_marbert_exp_B_lr2e5_epochs10/` | BertForSequenceClassification (MARBERTv2) | 60 | 162,887,484 | ✅ Present, not yet inference-tested |

### 2.2 Verification Performed

- All `config.json` files read successfully — architectures match original training
- All `model.safetensors` files loaded via `AutoModelForSequenceClassification.from_config` + `load_state_dict`
- All `tokenizer.json` and `tokenizer_config.json` files present and loadable via `AutoTokenizer.from_pretrained`
- Kandil7 inference test: `"اتصل بأحمد"` → `call_contact` (conf=0.995) ✅
- MASSIVE e8 inference test: `"عندك موعد بكره؟"` → `calendar_query` (conf=0.998) ✅

### 2.3 Preservation Commitment

No original model file will be overwritten, deleted, renamed, or modified. New specialized models will be saved to separate directories (see Section 12).

---

## 3. Phase 2 — Correct MASSIVE Evaluation Metrics (COMPLETE)

### 3.1 Bug Identified

**Files:** `scripts/finetune_massive_v3.py:177-185` and `scripts/run_experiment.py:164-171`

The per-class Calendar F1 calculation used:
```python
mask = np.array(yva) == ci
cal_f1 = f1_score(np.array(yva)[mask], p[mask], average="macro")
```

This is wrong because it selects only samples where the TRUE label equals `ci`, then computes macro-F1 across ALL predicted classes — including near-zero F1 for wrong classes — producing artificially deflated numbers (7–17%).

### 3.2 Fix Applied

Changed both files to:
```python
cal_f1s = f1_score(yva, p, labels=cal_indices, average=None, zero_division=0)
```

This computes per-class F1 across ALL validation samples for each calendar intent index, matching the methodology in `scripts/verify_labels_vs_original.py`.

### 3.3 Corrected Metrics (from existing saved validation logits)

| Experiment | Val Acc | calendar_query F1 | calendar_set F1 | calendar_remove F1 |
|------------|---------|-------------------|-----------------|--------------------|
| massive_exp_A_reproduced_seed0 | 0.8184 | 0.7470 (n=116) | 0.8318 (n=173) | 0.8276 (n=62) |
| massive_exp_A_reproduced_seed1 | 0.8172 | 0.7333 (n=116) | 0.8369 (n=173) | 0.8293 (n=62) |
| massive_exp_A_reproduced_seed2 | 0.8123 | 0.7025 (n=116) | 0.8156 (n=173) | 0.8500 (n=62) |
| massive_exp_B_lr2e5_epochs10_seed0 | 0.8152 | 0.7511 (n=116) | 0.8091 (n=173) | 0.8167 (n=62) |

**Conclusion:** Calendar intent performance is actually 70–85%, not 7–17%. The discrepancy was purely a metric calculation bug.

### 3.4 Test Set Contamination

**massive_exp_B_lr2e5_epochs10_seed0** evaluated on the leakage-free test set — test logits file exists (`massive_exp_B_lr2e5_epochs10_seed0_test_logits.npy`). Corrected test metrics:
- Test acc: 0.8249
- calendar_query F1: 0.7313 (n=119)
- calendar_set F1: 0.8623 (n=172)
- calendar_remove F1: 0.8333 (n=62)

**This test set is marked CONTAMINATED** — cannot be used for final evaluation claims. Future final evaluation must use a new untouched holdout or group-aware cross-validation.

### 3.5 Files Modified

- `scripts/finetune_massive_v3.py` — per-class F1 calculation corrected (lines 177–185)
- `scripts/run_experiment.py` — per-class F1 calculation corrected (lines 164–171)

---

## 4. Phase 3 — Establish Reliable Baselines

### 4.1 Kandil7 Baselines (VERIFIED)

| Metric | Value | Source | Verified |
|--------|-------|--------|----------|
| Test accuracy | 0.961 | `data/derived/kandil7_final_model_eval.txt` | ✅ |
| Test macro-F1 | 0.959 | `data/derived/kandil7_final_model_eval.txt` | ✅ |
| Test precision (macro) | 0.98 | baseline_kandil7.txt | ✅ |
| Test recall (macro) | 0.95 | baseline_kandil7.txt | ✅ |
| Train samples | 665 | kandil7_intents.txt | ✅ |
| Eval samples | 50 | kandil7_intents.txt | ✅ |
| Test samples | 102 | kandil7_intents.txt | ✅ |

Per-label test performance:
- call_contact: P=1.00, R=1.00, F1=1.00 (n=10)
- device_control: P=0.86, R=1.00, F1=0.92 (n=18)
- emergency: P=1.00, R=1.00, F1=1.00 (n=10)
- open_app: P=1.00, R=0.70, F1=0.82 (n=10)
- read_contacts: P=1.00, R=1.00, F1=1.00 (n=10)
- read_missed_calls: P=0.91, R=1.00, F1=0.95 (n=10)
- read_time: P=1.00, R=0.80, F1=0.89 (n=5)
- send_voice_message: P=1.00, R=1.00, F1=1.00 (n=9)
- send_whatsapp: P=1.00, R=1.00, F1=1.00 (n=10)
- set_alarm: P=1.00, R=1.00, F1=1.00 (n=10)

### 4.2 MASSIVE Baselines (VERIFIED via corrected calculation)

| Metric | Value | Source | Verified |
|--------|-------|--------|----------|
| Val accuracy (Exp B seed 0) | 0.8152 | verify_labels_vs_original.py | ✅ |
| Val macro-F1 (Exp B seed 0) | 0.7583 | training log (overall) | ✅ |
| Val acc (Exp A seed 0) | 0.8184 | verify_labels_vs_original.py | ✅ |
| calendar_query val F1 | 0.70–0.75 | verify_labels_vs_original.py | ✅ |
| calendar_set val F1 | 0.81–0.84 | verify_labels_vs_original.py | ✅ |
| calendar_remove val F1 | 0.82–0.85 | verify_labels_vs_original.py | ✅ |
| Train samples (leakage-free) | 11,625 | leakage_free_splits | ✅ |
| Val samples (leakage-free) | 2,451 | leakage_free_splits | ✅ |
| Test samples (leakage-free) | 2,445 | leakage_free_splits | ✅ |

**BUGGY metrics (DO NOT USE):** Training logs show calendar F1 of 7–17% — these are from the buggy calculation and are invalid.

### 4.3 NIYYAH Paired Evaluation (COMPLETE)

Only 3 NIYYAH intents have valid mappings in BOTH models:
- "إرسال رسالة" → SEND_MESSAGE: Kandil7 51.4% vs MASSIVE 23.7%
- "الاستعلام عن الوقت" → QUERY_TIME: Kandil7 90.7% vs MASSIVE 23.3%
- "ضبط منبّه" → SET_ALARM: Kandil7 88.3% vs MASSIVE 75.3%

Shared samples: 158. Original evaluation was unfair (263 vs 1,103 samples, different intents).

---

## 5. Phase 4 — Data Inspection for SANAD Specialization (COMPLETE)

### 5.1 Dataset Inventory

| Dataset | Path | Size | Labels | Language/Dialect | Verified |
|---------|------|------|--------|------------------|----------|
| Kandil7 train | `raw/egyptian-voice-commands/egyptian_voice_commands/train.jsonl` | 665 | 10 | Egyptian Arabic | ✅ |
| Kandil7 eval | `raw/egyptian-voice-commands/egyptian_voice_commands/eval.jsonl` | 50 | 10 | Egyptian Arabic | ✅ |
| Kandil7 test | `raw/egyptian-voice-commands/egyptian_voice_commands/test.jsonl` | 102 | 10 | Egyptian Arabic | ✅ |
| MASSIVE train (ar-SA) | `raw/massive_ar/ar-SA/train/0000.parquet` | 11,514 | 60 | MSA (ar-SA) | ✅ |
| MASSIVE validation (ar-SA) | `raw/massive_ar/ar-SA/validation/0000.parquet` | 2,033 | 59 | MSA (ar-SA) | ✅ |
| MASSIVE test (ar-SA) | `raw/massive_ar/ar-SA/test/0000.parquet` | 2,974 | 59 | MSA (ar-SA) | ✅ |
| MASSIVE leakage-free train | `experiments/dataset_audit/leakage_free_splits/train.parquet` | 11,625 | 60 | MSA (ar-SA) | ✅ |
| MASSIVE leakage-free validation | `experiments/dataset_audit/leakage_free_splits/validation.parquet` | 2,451 | 60 | MSA (ar-SA) | ✅ |
| MASSIVE leakage-free test | `experiments/dataset_audit/leakage_free_splits/test.parquet` | 2,445 | 60 | MSA (ar-SA) | ✅ |
| NIYYAH train | Hugging Face `niyyah/niyyah` | 7,352 | 30 | Arabic (multiple dialects) | ✅ (inspected via script) |
| NIYYAH validation | Hugging Face `niyyah/niyyah` | 1,573 | 30 | Arabic | ✅ |
| NIYYAH test | Hugging Face `niyyah/niyyah` | 1,575 | 30 | Arabic | ✅ |

### 5.2 Source-Label Compatibility Mapping

#### Kandil7 → SANAD Communication & Emergency (4 labels)

| SANAD Label | Source Intent(s) | Train | Eval | Test | Compatibility |
|-------------|-----------------|-------|------|------|---------------|
| CALL_CONTACT | call_contact | 76 | 5 | 10 | ✅ Direct |
| SEND_MESSAGE | send_whatsapp (42) + send_voice_message (30) | 72 | 10 | 19 | ✅ Direct (merged) |
| SOS | emergency | 45 | 5 | 10 | ✅ Direct |
| CONFIRM_SOS | (no direct source) | 0 | 0 | 0 | ❌ Missing — must derive from soft-emergency cases |

**Total Kandil7 SANAD-mappable samples:** Train=193, Eval=20, Test=39
**CONFIRM_SOS:** 0 samples — requires synthetic data or rule-based derivation

#### MASSIVE → SANAD Medication & Appointments (7 labels)

| SANAD Label | Source Intent(s) | Train | Val | Test | Compatibility |
|-------------|-----------------|-------|-----|------|---------------|
| GET_APPOINTMENTS | calendar_query (32) | 559 | 116 | 119 | ✅ Direct |
| CREATE_APPOINTMENT | calendar_set (50) | 805 | 173 | 172 | ✅ Direct |
| CANCEL_APPOINTMENT | calendar_remove (30) | 302 | 62 | 62 | ✅ Direct |
| GET_MEDICATIONS | NONE | 0 | 0 | 0 | ❌ Missing |
| GET_MEDICATION_SCHEDULE | NONE | 0 | 0 | 0 | ❌ Missing |
| CREATE_MEDICATION_REMINDER | NONE (alarm_set exists but not med-specific) | 0 | 0 | 0 | ❌ Missing |
| UPDATE_MEDICATION_STATUS | NONE | 0 | 0 | 0 | ❌ Missing |

**Total MASSIVE SANAD-mappable samples:** Train=1,666, Val=351, Test=353
**Medication labels (4):** 0 samples across all splits — entirely missing

### 5.3 Data Gaps Identified

| Gap | Severity | Impact |
|-----|----------|--------|
| Kandil7 CONFIRM_SOS: 0 samples | High | Cannot train without synthetic/derived data |
| MASSIVE all 4 medication labels: 0 samples | Critical | Cannot train without entirely new data collection |
| MASSIVE medication labels require MSA Arabic data | Critical | Must collect Arabic healthcare medication utterances |
| Kandil7 Egyptian dialect vs MASSIVE MSA | Medium | Models cannot share data directly |
| Class imbalance: device_control=293 vs read_contacts=8 (Kandil7 train) | Medium | May need weighting or resampling |
| Class imbalance: calendar_set=805 vs calendar_remove=302 (MASSIVE train) | Low | Moderate imbalance, manageable |

### 5.4 Duplicate / Leakage Status

- `scripts/audit_leakage_v4.py` — complete dataset audit with exact/lexical/semantic near-duplicate detection
- `scripts/create_leakage_free_splits.py` — creates leakage-free splits using exact duplicate clustering + stratified group splitting
- MASSIVE leakage-free splits verified: 0% label mismatch with original data
- Near-duplicate detection uses MinHash (lexical) + MARBERTv2 embeddings (semantic)

### 5.5 Unified Source Dataset Collection Strategy

**Approach:** One unified source collection, then two separately filtered model-specific datasets.

1. **Unified source pool:** Combine Kandil7 (Egyptian Arabic) + MASSIVE ar-SA (MSA) + NIYYAH (multi-dialect Arabic) into a single source pool with provenance tags
2. **Filter by model:** Egyptian-dialect samples → Kandil7 pool; MSA samples → MASSIVE pool
3. **Filter by SANAD labels:** Keep only samples mapping to each model's target SANAD labels
4. **No cross-contamination:** Kandil7 never sees MSA data; MASSIVE never sees Egyptian data

---

## 6. Phase 5 — Implementation Plan (THIS DOCUMENT)

### 6.1 Kandil7 Dataset Preparation Plan

**Scope:** 4-label Communication & Emergency model

**Data sources:**
1. `raw/egyptian-voice-commands/egyptian_voice_commands/train.jsonl` — 665 samples, 10 intents
2. `raw/egyptian-voice-commands/egyptian_voice_commands/eval.jsonl` — 50 samples, 10 intents
3. `raw/egyptian-voice-commands/egyptian_voice_commands/test.jsonl` — 102 samples, 10 intents

**Label mapping:**
| Kandil7 Source | SANAD Target | New Label ID |
|---------------|-------------|--------------|
| call_contact | CALL_CONTACT | 0 |
| send_whatsapp | SEND_MESSAGE | 1 |
| send_voice_message | SEND_MESSAGE | 1 |
| emergency | SOS | 2 |
| CONFIRM_SOS (derived) | CONFIRM_SOS | 3 |

**CONFIRM_SOS derivation strategy:** Since no CONFIRM_SOS samples exist, options:
- **Option A:** Derive from Kandil7 `emergency` samples that contain soft-emergency keywords (e.g., "يبدو أنك في موقف طارئ" patterns) — estimated 5–10 samples from train
- **Option B:** Synthetic generation using LLM or template-based Arabic emergency confirmation utterances — estimated 20–50 samples
- **Option C:** Rule-based — any emergency-classified sample with low confidence or follow-up context → CONFIRM_SOS

**Excluded intents (NOT in SANAD scope):** device_control, open_app, read_contacts, read_missed_calls, read_time, set_alarm

**Preparation steps (NOT to be executed yet):**
1. Load train/eval/test JSONL
2. Extract function/argument from assistant messages
3. Map to 4 SANAD labels using table above
4. Filter out non-SANAD samples
5. Derive CONFIRM_SOS samples (method TBD — decision needed)
6. Apply leakage-free deduplication using `scripts/audit_leakage_v4.py` + `scripts/create_leakage_free_splits.py`
7. Split into train/val/test with stratified group splitting

**Estimated final counts (conservative):**
- Train: ~193 (verified) + CONFIRM_SOS synthetic (TBD)
- Val: ~20 (verified) + CONFIRM_SOS synthetic (TBD)
- Test: ~39 (verified) + CONFIRM_SOS synthetic (TBD)

### 6.2 MASSIVE Dataset Preparation Plan

**Scope:** 7-label Medication & Appointments model

**Data sources:**
1. `raw/massive_ar/ar-SA/train/0000.parquet` — 11,514 samples, 60 intents
2. `raw/massive_ar/ar-SA/validation/0000.parquet` — 2,033 samples, 59 intents
3. `raw/massive_ar/ar-SA/test/0000.parquet` — 2,974 samples, 59 intents
4. `experiments/dataset_audit/leakage_free_splits/` — leakage-free splits (preferred)

**Label mapping:**
| MASSIVE Source | Intent ID | SANAD Target | New Label ID |
|---------------|-----------|-------------|--------------|
| calendar_query | 32 | GET_APPOINTMENTS | 0 |
| calendar_set | 50 | CREATE_APPOINTMENT | 1 |
| calendar_remove | 30 | CANCEL_APPOINTMENT | 2 |
| NONE | — | GET_MEDICATIONS | 3 |
| NONE | — | GET_MEDICATION_SCHEDULE | 4 |
| NONE | — | CREATE_MEDICATION_REMINDER | 5 |
| NONE | — | UPDATE_MEDICATION_STATUS | 6 |

**Excluded intents (NOT in SANAD scope):** All other 53 MASSIVE intents

**Medication data gap (CRITICAL):** All 4 medication labels have ZERO existing samples. Must collect new Arabic healthcare medication utterances. Proposed approaches:
- **Option A:** Manual data collection — write Arabic medication utterances (estimated 100–200 per label = 400–800 total)
- **Option B:** LLM-synthesized Arabic medication utterances, then human review
- **Option C:** Template-based generation with slot variation (medication names, times, frequencies)

**Preparation steps (NOT to be executed yet):**
1. Load leakage-free MASSIVE splits from `experiments/dataset_audit/leakage_free_splits/`
2. Map calendar intents to 3 SANAD appointment labels
3. Collect/synthesize medication data for 4 missing labels
4. Apply leakage-free deduplication across combined pool
5. Split into train/val/test with stratified group splitting

**Estimated final counts:**
- Appointment labels: Train=1,666 (verified), Val=351 (verified), Test=353 (verified)
- Medication labels: Train=TBD, Val=TBD, Test=TBD (requires new data collection)

### 6.3 Splitting Strategy

**Method:** Cluster-aware stratified group splitting (from `scripts/create_leakage_free_splits.py`)

**Steps:**
1. Cluster near-duplicate samples using MinHash (lexical) + MARBERTv2 embeddings (semantic)
2. Assign entire clusters to same split (prevents leakage)
3. Stratify by label within each split
4. Target ratios: Train 70% / Val 15% / Test 15%

**Per-model split targets (estimated):**

Kandil7:
- Train: ~135–150 samples
- Val: ~30–35 samples
- Test: ~30–35 samples

MASSIVE:
- Train: ~1,200–1,400 samples (appointments + medication)
- Val: ~250–300 samples
- Test: ~250–300 samples

**Note:** Kandil7 dataset is very small (< 250 total). Consider group k-fold cross-validation instead of single split for reliable evaluation.

### 6.4 Fine-Tuning Strategy

**Models:** Replace classification heads on original MARBERT checkpoints; preserve original checkpoints unchanged.

**Kandil7 specialization:**
- Base: `models/kandil7_marbert/` (MARBERT, 10 labels)
- New head: 4 labels (CALL_CONTACT, SEND_MESSAGE, SOS, CONFIRM_SOS)
- Output path: `models/kandil7_sanad_comm_emergency/` (new directory, does not overwrite original)
- Max length: 32 (matches current Kandil7 usage in router)
- Learning rate: 3e-5 (baseline from existing Kandil7 training)
- Epochs: 10 (baseline from existing Kandil7 training)
- Batch size: 16 (matches existing Kandil7 training)

**MASSIVE specialization:**
- Base: `models/massive_marbert_e8/` (MARBERTv2, 60 labels)
- New head: 7 labels (3 appointment + 4 medication)
- Output path: `models/massive_sanad_med_appt/` (new directory, does not overwrite original)
- Max length: 48 (matches current MASSIVE usage in router)
- Learning rate: 2e-5 (baseline from Exp B)
- Epochs: 10 (baseline from Exp B)
- Batch size: 2 with grad_accum=8 (effective 16, matches Exp B)

**Training script:** `scripts/finetune_massive_v3.py` (with corrected F1 calculation) — adapt for Kandil7 or create `scripts/finetune_kandil7_sanad.py`

**Class weights:** Consider `inv_freq` or `inv_sqrt` weighting due to class imbalance (especially Kandil7 CONFIRM_SOS and MASSIVE medication labels)

**Checkpoint preservation:** Original `models/kandil7_marbert/` and `models/massive_marbert_e8/` remain untouched. New models saved to separate paths.

### 6.5 Evaluation Strategy

**Per-model evaluation:**

| Metric | Method |
|--------|--------|
| Accuracy | `sklearn.metrics.accuracy_score` |
| Macro-F1 | `sklearn.metrics.f1_score(average="macro")` |
| Per-label F1 | `sklearn.metrics.f1_score(average=None, zero_division=0)` |
| Per-label P/R/F1 | `sklearn.metrics.classification_report` |
| Confusion matrix | `sklearn.metrics.confusion_matrix` |

**Kandil7 evaluation:** Test set from leakage-free split (estimated ~35 samples — very small, consider bootstrap CI)

**MASSIVE evaluation:** Test set from leakage-free split (estimated ~300 samples)

**Router integration testing:** Test end-to-end routing with specialized models via `scripts/nlu_router.py`

**McNemar's test:** Compare specialized vs original models on shared samples

**Bootstrap confidence intervals:** For macro-F1 and per-label metrics

**Contaminated test set:** `massive_exp_B_lr2e5_epochs10_seed0_test_logits.npy` — marked contaminated, NOT for final claims

### 6.6 Router Integration Strategy

**Current router:** `scripts/nlu_router.py` — 8-step cascade:
1. Rules → emergency gate → call-verb → MASSIVE calendar → Kandil7 → veto → fallback

**Label mapping already in router:**
```python
KANDIL_MAP = {"call_contact": "CALL_CONTACT", "send_whatsapp": "SEND_MESSAGE", "send_voice_message": "SEND_MESSAGE"}
MASSIVE_MAP = {"calendar_query": "GET_APPOINTMENTS", "calendar_set": "CREATE_APPOINTMENT", "calendar_remove": "CANCEL_APPOINTMENT"}
```

**Changes needed for specialized models:**
1. Update model paths in `nlu_router.py`:
   - `KANDIL` → `models/kandil7_sanad_comm_emergency/`
   - `MASSIVE` → `models/massive_sanad_med_appt/`
2. Update `id2label` expectations for 4-label and 7-label outputs
3. Add SANAD-specific label mappings for new labels (CONFIRM_SOS, medication labels)
4. Router selection logic:
   - Call-verbs → Kandil7 (CALL_CONTACT, SEND_MESSAGE)
   - Medical context + calendar → MASSIVE (appointment labels)
   - Emergency keywords → Kandil7 (SOS, CONFIRM_SOS)
   - Medication keywords → MASSIVE (medication labels)

**Restriction:** Do NOT modify the existing Router during this planning phase. Router changes are implementation-phase work.

### 6.7 Risks and Mitigation

| Risk | Severity | Mitigation |
|------|----------|------------|
| Kandil7 CONFIRM_SOS: 0 existing samples | High | Derive from emergency soft cases or synthetic generation; decision needed before training |
| MASSIVE medication labels: 0 existing samples | Critical | Must collect/synthesize Arabic medication data before any training can proceed |
| Kandil7 dataset very small (< 250 samples) | High | Use group k-fold cross-validation; consider data augmentation |
| Class imbalance (device_control=293 vs read_contacts=8 in Kandil7) | Medium | Use class weights (inv_freq/inv_sqrt) during training |
| Egyptian dialect (Kandil7) vs MSA (MASSIVE) incompatibility | Medium | Never share data between models; keep separate pipelines |
| Test set contamination (Exp B seed 0) | Medium | Use new untouched holdout or cross-validation for final claims |
| Router integration complexity | Medium | Test incrementally; keep original models as fallback |

### 6.8 Directory Structure

```
E:\code\python\sanad_ai\
├── models\
│   ├── kandil7_marbert\              # ORIGINAL — DO NOT MODIFY
│   ├── massive_marbert_e8\            # ORIGINAL — DO NOT MODIFY
│   ├── massive_marbert_v2e8\          # ORIGINAL — DO NOT MODIFY
│   ├── massive_marbert_exp_B_lr2e5_epochs10\  # ORIGINAL — DO NOT MODIFY
│   ├── kandil7_sanad_comm_emergency\  # NEW — specialized 4-label model (to be created)
│   └── massive_sanad_med_appt\        # NEW — specialized 7-label model (to be created)
├── scripts\
│   ├── finetune_massive_v3.py         # FIXED — corrected F1 calculation
│   ├── run_experiment.py              # FIXED — corrected F1 calculation
│   ├── finetune_kandil7_marbert.py    # existing Kandil7 training
│   ├── nlu_router.py                  # existing router — DO NOT MODIFY in planning
│   ├── audit_leakage_v4.py            # existing leakage audit
│   ├── create_leakage_free_splits.py  # existing split creation
│   └── verify_labels_vs_original.py   # existing verification script
├── data\
│   ├── derived\
│   │   ├── kandil7_intents.txt        # existing inspection
│   │   ├── massive_report.txt         # existing inspection
│   │   └── leakage_free_splits\       # existing MASSIVE splits
│   └── raw\
│       ├── egyptian-voice-commands\   # Kandil7 source
│       └── massive_ar\                # MASSIVE source
├── experiments\
│   └── dataset_audit\
│       ├── leakage_free_splits\       # existing MASSIVE leakage-free splits
│       └── verify_labels_report.txt   # existing verification report
├── SANAD_NLU_SPECIALIZATION_PLAN.md   # THIS FILE
└── tests\                             # existing test results
```

### 6.9 Implementation Order (Pending Approval)

1. **Approve this plan** (current step)
2. **Collect/synthesize medication data** for MASSIVE 4 missing labels (blocker)
3. **Derive CONFIRM_SOS data** for Kandil7 (blocker)
4. **Prepare Kandil7 SANAD dataset** (4 labels, leakage-free split)
5. **Prepare MASSIVE SANAD dataset** (7 labels, leakage-free split)
6. **Fine-tune Kandil7 specialized model** (save to new path, preserve original)
7. **Fine-tune MASSIVE specialized model** (save to new path, preserve original)
8. **Evaluate both specialized models** (per-label metrics, confidence intervals)
9. **Integrate with Router** (update model paths and label mappings)
10. **End-to-end system testing** (router + specialized models + response templates)

### 6.10 Decisions Needing User Approval

| Decision | Options | Recommendation |
|----------|---------|----------------|
| CONFIRM_SOS data source | A: Derive from emergency soft cases / B: Synthetic generation / C: Rule-based | Option B (synthetic) — most controllable |
| Medication data source | A: Manual collection / B: LLM-synthesized + review / C: Template-based | Option B (LLM + review) — balances quality and volume |
| Kandil7 split strategy | A: Single train/val/test / B: Group k-fold CV | Option B (k-fold) — dataset too small for single split |
| Class weighting | A: None / B: inv_freq / C: inv_sqrt | Option B (inv_freq) — addresses severe imbalance |
| MASSIVE base model | A: massive_marbert_e8 / B: massive_marbert_exp_B | Option A (e8) — already verified, simpler |
| Final evaluation holdout | A: New leakage-free split / B: Group k-fold CV | Option B (k-fold) — avoids contamination issues |

---

## 7. Verification Checklist (Before Any Training)

- [ ] Original Kandil7 checkpoint intact at `models/kandil7_marbert/`
- [ ] Original MASSIVE checkpoints intact at `models/massive_marbert_e8/`, `models/massive_marbert_v2e8/`, `models/massive_marbert_exp_B_lr2e5_epochs10/`
- [ ] Metric bug fixed in `finetune_massive_v3.py` and `run_experiment.py`
- [ ] Corrected F1 validated against existing saved logits (70–85% confirmed)
- [ ] Exp B Seed 0 test set marked contaminated
- [ ] Kandil7 SANAD label mapping documented (4 labels)
- [ ] MASSIVE SANAD label mapping documented (7 labels)
- [ ] Medication data gap identified (0 samples — requires collection)
- [ ] CONFIRM_SOS data gap identified (0 samples — requires derivation)
- [ ] This plan document written and ready for approval

---

**Next action:** Await user approval to proceed with Phase 5 implementation (data collection for medication labels and CONFIRM_SOS derivation). No training, dataset modification, or router changes will occur until approved.