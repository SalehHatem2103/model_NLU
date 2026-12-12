# SANAD NLU Hybrid Architecture

## Overview

This document describes the hybrid NLU architecture for SANAD Arabic healthcare intent classification. The system combines:

1. **ARBERTv2** (fine-tuned on MASSIVE Arabic) for 3 appointment intents
2. **Rule-based classification** for 4 medication intents
3. **Kandil7** for call/message/emergency classification
4. **SOS Gate** for emergency detection
5. **VETO system** for out-of-scope detection

## 7 SANAD Intents

| Intent | Handler | Description |
|--------|---------|-------------|
| `GET_APPOINTMENTS` | ARBERTv2 (calendar_query) | List upcoming appointments |
| `CREATE_APPOINTMENT` | ARBERTv2 (calendar_set) | Book new appointment |
| `CANCEL_APPOINTMENT` | ARBERTv2 (calendar_remove) | Cancel existing appointment |
| `GET_MEDICATIONS` | Rules | List user's medications |
| `GET_MEDICATION_SCHEDULE` | Rules | Ask about medication timing/schedule |
| `CREATE_MEDICATION_REMINDER` | Rules | Create medication reminder/alarm |
| `UPDATE_MEDICATION_STATUS` | Rules | Report taken/skipped medication |

## Routing Priority (nlu_router.py)

The `route()` function executes in this order:

1. **SOS Gate** - Strong keywords → `SOS`, Soft keywords → `CONFIRM_SOS`
2. **Non-medical exclusion** - Restaurant, hotel, travel, etc. → `OUT_OF_SCOPE`
3. **Medical contact** - "اتصل بالدكتور" → fallback to model
4. **SOS Gate (fallback)** - Kandil7 emergency → `SOS`/`CONFIRM_SOS`
5. **Kandil7 Call/Message** - Explicit call/message verbs → `CALL_CONTACT`/`SEND_MESSAGE`
6. **Medication Rules** - Rule-based classification for 4 medication intents ← **NEW**
7. **ARBERTv2 (MASSIVE)** - 60-class classification mapped via `MASSIVE_MAP`
8. **Kandil7 Fallback** - Call/message/emergency if not caught above
9. **VETO** - 60 MASSIVE labels that force `OUT_OF_SCOPE`
10. **Default** → `OUT_OF_SCOPE`

## Medication Rule Logic (route_command.py)

### Word Sets

```python
# GET_MEDICATIONS - List medications
LIST_MED_WORDS = {"عرض", "وريني", "ورني", "أظهر", "أعرض", "إيه", "ايه", "قائمة", "لستة", "كل", "الكل", "ديلي"}

# GET_MEDICATION_SCHEDULE - Ask about timing
SCHEDULE_WORDS = {"مواعيد", "جدول", "إمتى", "امتى", "متى", "الساعة", "ميعاد", "وقت"}

# CREATE_MEDICATION_REMINDER - Create reminder
REMINDER_CREATE_WORDS = {"فكرني", "نبهني", "ذكرني", "اضبط", "حط", "عمل", "اعمل", "اضافة", "أضف", "ضيف"}

# UPDATE_MEDICATION_STATUS - Report taken/skipped
STATUS_UPDATE_WORDS = {"أخدت", "اخدت", "أخذت", "سجل", "تاكيد", "تأكيد", "انتهيت", "خلصت", "تممت"}
STATUS_NEGATION_WORDS = {"مأخدتش", "ماخدتش", "ماخدتهاش", "ما أخدتش", "مااخدتش", "اخدتش", "لم آخذ", "لم اخذ", "نسيت", "نسيان", "فوته", "فوتني", "skipped", "missed"}
```

### Priority Logic (in rule_route())

1. **UPDATE_MEDICATION_STATUS** (highest priority)
   - Requires: MED keyword + (past tense verb OR negation word)
   - Past tense: `أخدت`, `اخدت`, `أخذت`, `انتهيت`, `خلصت`, `تممت`
   - Negation: any word in `STATUS_NEGATION_WORDS`
   - Excludes: reminder creation words + time/alarm context

2. **GET_MEDICATIONS**
   - Requires: MED keyword + list word (`LIST_MED_WORDS`)
   - Excludes: schedule words, reminder words, alarm words, timed reminders

3. **CREATE_MEDICATION_REMINDER**
   - Requires: MED keyword + (reminder word OR alarm word OR remind word + time)
   - Excludes: negation words

4. **Cancel verb check** (before schedule)
   - MED keyword + cancel verb (`CANCEL_VERBS`) → returns `None` (model fallback)

5. **GET_MEDICATION_SCHEDULE**
   - Requires: MED keyword + schedule word (`SCHEDULE_WORDS`)

6. **CREATE_VERBS fallback**
   - MED keyword + create verb → `GET_MEDICATION_SCHEDULE`

7. **MED keyword alone fallback**
   - MED keyword only → `GET_MEDICATION_SCHEDULE`

### Negation Handling

The system distinguishes between:
- **Positive status**: `أخدت الدواء` → `UPDATE_MEDICATION_STATUS` (detail: `medication+status+taken`)
- **Negative status**: `مأخدتش الدواء`, `ما أخدتش الدواء`, `نسيت أخد الدواء` → `UPDATE_MEDICATION_STATUS` (detail: `medication+status+negation`)

Key implementation:
- `STATUS_NEGATION_WORDS` includes both combined forms (`ماخدتش`) and split forms (`اخدتش` with `ما` prefix)
- Past tense verbs are checked separately from negation words
- Reminder creation words with time context take priority over status update

### Ambiguity Rejection

Cases that return `None` (fallback to ARBERTv2):
- Cancel verbs with medication: `ألغي ميعاد الدواء`
- Communication verbs with medication context: `اتصل بالصيدلية` (handled by Kandil7)
- Non-medical booking with medication word: (filtered by `NON_MEDICAL_BOOKING`)

## Model Checkpoints

| Model | Path | Classes | Use Case |
|-------|------|---------|----------|
| ARBERTv2 | `models/ARBERTv2_C_inv_freq` | 60 (MASSIVE) | Appointment intents |
| MASSIVE (legacy) | `models/massive_marbert_e8` | 60 (MASSIVE) | Rollback only |
| Kandil7 | `models/kandil7_marbert` | 7 | Call/Message/Emergency |

**ARBERTv2 Config:**
- Base: `UBC-NLP/ARBERTv2`
- Training: MASSIVE Arabic (ar-SA), 8 epochs, lr=3e-5
- Class weights: inverse frequency
- Accuracy: 85.0%, Macro-F1: 81.8%

## MASSIVE_MAP (ARBERTv2 → SANAD)

```python
MASSIVE_MAP = {
    "calendar_query": "GET_APPOINTMENTS",    # idx 32
    "calendar_set": "CREATE_APPOINTMENT",    # idx 50
    "calendar_remove": "CANCEL_APPOINTMENT", # idx 30
}
```

## VETO Labels (Force OUT_OF_SCOPE)

60 MASSIVE labels that override predictions:
- Audio controls, IoT device controls, cooking, music, podcasts, games, etc.
- Full list in `nlu_router.py: VETO` set

## Normalization Pipeline

All text passes through `normalize()` before matching:
1. Remove diacritics (tashkeel)
2. Unify hamza: `أإآ` → `ا`
3. Unify ya: `ى` → `ي`
4. Unify ta marbuta: `ة` → `ه`
5. Remove hamza: `ؤءئ` → `و ي ي`
6. Remove punctuation
7. Collapse whitespace

`candidates()` generates prefix/suffix variants for fuzzy matching:
- Prefixes: `وال`, `بال`, `فال`, `كال`, `لل`, `ال`, `و`, `ب`, `ل`, `ف`, `ك`, `ها`
- Suffixes: `ي`, `ك`, `ه`, `نا`, `ها`, `هم`, `لي`

## Evaluation Results (Held-out Dataset: 493 samples)

| Category | Accuracy | Notes |
|----------|----------|-------|
| **Appointments** (B_Appointments) | **99.0%** | Exceeds ARBERTv2 baseline (85%) |
| CREATE_APPOINTMENT | 100% | |
| CANCEL_APPOINTMENT | 100% | |
| GET_APPOINTMENTS | 97% | |
| **Medication Rules** (C_Medication) | **63%** | Low due to MANAGE_MEDICATION label mismatch |
| CREATE_MEDICATION_REMINDER | 100% (P=97%, R=100%) | Exceeds targets (P≥90%, R≥80%) |
| GET_MEDICATION_SCHEDULE | 81% recall, 46% precision | Precision low due to MANAGE_MEDICATION confusion |
| MANAGE_MEDICATION | 0% | Not a SANAD intent (dataset legacy label) |
| **Emergency/SOS** (D_Emergency_SOS) | **76%** | SOS gate + veto interactions |
| SOS | 80% | Some emergency phrases vetoed by MASSIVE |
| CONFIRM_SOS | 68% | Soft symptoms trigger STRONG gate |
| **Calls/Messages** (A_Calls_Messages) | **85%** | |
| CALL_CONTACT | 88% | |
| SEND_MESSAGE | 79% | |
| **Out of Scope** (E_Out_Of_Scope) | **98%** | False positive rate: 2% (<5% target) |

## Rollback Procedure

To revert to previous MASSIVE model:

1. Edit `scripts/nlu_router.py` line 11:
   ```python
   # Change from:
   MASSIVE = str(ROOT / "models/ARBERTv2_C_inv_freq")
   # To:
   MASSIVE = str(ROOT / "models/massive_marbert_e8")
   ```

2. Revert medication rule changes in `scripts/route_command.py`:
   - Remove `LIST_MED_WORDS`, `SCHEDULE_WORDS`, `REMINDER_CREATE_WORDS`, `STATUS_UPDATE_WORDS`, `STATUS_NEGATION_WORDS`
   - Restore original `rule_route()` medication logic (returned `MANAGE_MEDICATION`)

3. Both model checkpoints preserved - no retraining needed

## Changed Files

| File | Changes |
|------|---------|
| `scripts/nlu_router.py` | Line 11: MASSIVE path → ARBERTv2; Added medication rule handling in `route()` |
| `scripts/route_command.py` | Extended word sets; Rewrote medication logic in `rule_route()` with 4-intent classification |
| `scripts/tests/test_medication_rules.py` | New unit test file |

## Testing

Run unit tests:
```bash
cd E:\code\python\sanad_ai
py scripts\tests\test_medication_rules.py
```

Run full evaluation:
```bash
cd E:\code\python\sanad_ai
py scripts\evaluate.py
```