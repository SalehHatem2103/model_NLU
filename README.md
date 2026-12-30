# SANAD NLU

**Smart Healthcare Assistant for Elderly People — Natural Language Understanding Module**

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com)
[![Transformers](https://img.shields.io/badge/Transformers-4.46-orange.svg)](https://huggingface.co/docs/transformers)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-Internal%20Use%20Only-lightgrey.svg)](#license)
[![Status](https://img.shields.io/badge/Status-Active%20Development-yellow.svg)]()

---

## Table of Contents

- [Project Overview](#project-overview)
- [System Architecture](#system-architecture)
- [Models](#models)
- [Evaluation Results](#evaluation-results)
- [Supported Intents](#supported-intents)
- [API Documentation](#api-documentation)
- [Installation & Setup](#installation--setup)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Limitations & Future Work](#limitations--future-work)
- [License](#license)

---

## Project Overview

**SANAD NLU** is the Natural Language Understanding module of the SANAD Smart Healthcare Assistant, designed for Arabic-speaking elderly users. It converts unstructured Arabic voice or text commands into structured intent and slot information that the backend can execute.

The NLU module handles **healthcare-related interactions** including:

| Domain | Capabilities |
|--------|--------------|
| **Medications** | List medications, check schedules, create reminders, log taken/skipped doses |
| **Appointments** | View upcoming appointments, book new appointments, cancel appointments |
| **Communication** | Call linked contacts, send internal messages via SANAD platform |
| **Emergency** | Detect medical SOS requests, confirm potential emergencies |
| **General** | Handle unclear requests, reject out-of-scope commands |

**Architecture Principle:** The NLU service performs **intent classification + slot extraction only**. All database access, entity resolution, business logic, and external API calls remain in the Backend. The Backend developer consumes structured JSON — no PyTorch, Transformers, or model downloads required.

---

## System Architecture

The hybrid NLU pipeline combines transformer-based classifiers with rule-based detection, orchestrated by a deterministic router.

```mermaid
flowchart TD
    A[Arabic User Text] --> B[Text Normalization]
    B --> C{Hybrid NLU Router}

    C --> D[Rule-Based Medication Detection]
    C --> E[ARBERTv2 Classifier<br/>60-class MASSIVE]
    C --> F[Kandil7 Classifier<br/>10-class MARBERT]
    C --> G[SOS Gate<br/>Healthcare-only]

    D --> H[Intent + Slots]
    E --> H
    F --> H
    G --> H

    H --> I{Backend Status<br/>Resolution}
    I --> J[Structured NLU Response]
    J --> K[Backend Executes Operation]
    K --> L[Response Rendering<br/>Arabic Templates]
    L --> M[Final Arabic Response]

    style C fill:#f9f,stroke:#333
    style D fill:#bbf,stroke:#333
    style E fill:#bfb,stroke:#333
    style F fill:#bfb,stroke:#333
    style G fill:#fbb,stroke:#333
```

### Routing Priority (Implemented in `scripts/nlu_router.py`)

1. **Rule-Based Medication** — 4 distinct intents via keyword patterns with negation handling
2. **SOS Gate** — STRONG keywords → `SOS`; SOFT keywords + call verb → `CONFIRM_SOS`
3. **Emergency Call Rules** — "اتصل بالإسعاف" → `CALL_CONTACT` (not SOS)
4. **Non-Medical Exclusion** — Non-healthcare commands → `OUT_OF_SCOPE`
5. **Medical Contact Rules** — "كلم الدكتور", "هات لي الصيدلي" → `CALL_CONTACT`
6. **Message Platform Rules** — "واتساب/تيليجرام" + contact → `SEND_MESSAGE`
7. **ARBERTv2 (MASSIVE_MAP)** — `calendar_query/set/remove` → 3 appointment intents
8. **Kandil7 (KANDIL_MAP)** — `call_contact`, `send_whatsapp/voice` → 2 communication intents
9. **VETO** — MASSIVE labels mapped to out-of-scope → `OUT_OF_SCOPE`
10. **Fallback** → `OUT_OF_SCOPE` / `UNCLEAR`

---

## Models

### ARBERTv2 (`models/ARBERTv2_C_inv_freq`)

| Property | Value |
|----------|-------|
| **Base Model** | `UBC-NLP/ARBERTv2` |
| **Task** | 60-class MASSIVE v1 intent classification (Arabic) |
| **Fine-tuning Method** | Inverse-frequency class weighting |
| **Best Epoch** | 8 |
| **Validation Accuracy** | **84.99%** |
| **Validation Macro-F1** | **81.79%** |
| **Validation Weighted-F1** | **84.98%** |
| **Validation Macro-Precision** | **82.96%** |
| **Validation Macro-Recall** | **82.13%** |
| **Checkpoint Size** | ~624 MB (model.safetensors: 621 MB) |

**Intent Mapping (MASSIVE_MAP):**
- `calendar_query` (idx 32) → `GET_APPOINTMENTS`
- `calendar_set` (idx 50) → `CREATE_APPOINTMENT`
- `calendar_remove` (idx 30) → `CANCEL_APPOINTMENT`

**Note:** Metrics above are **validation set** results from training (best_summary.json). Test-set evaluation of the integrated router shows 99% accuracy on appointment intents (see [Evaluation Results](#evaluation-results)).

### Kandil7 (`models/kandil7_marbert`)

| Property | Value |
|----------|-------|
| **Base Model** | MARBERT (Arabic BERT) |
| **Task** | 10-class intent classification |
| **Labels** | `call_contact`, `device_control`, `emergency`, `open_app`, `read_contacts`, `read_missed_calls`, `read_time`, `send_voice_message`, `send_whatsapp`, `set_alarm` |
| **Checkpoint Size** | ~624 MB (model.safetensors: 621 MB) |

**Intent Mapping (KANDIL_MAP):**
- `call_contact` → `CALL_CONTACT`
- `send_whatsapp` / `send_voice_message` → `SEND_MESSAGE`

**Note:** Kandil7's standalone classification accuracy is reported below on the held-out test set (see `data/derived/kandil7_final_model_eval.txt`). Its performance is also measured as part of the integrated NLU pipeline (see [Evaluation Results](#evaluation-results)).

**Standalone metrics (held-out test, saved model with seed 0):**

| Metric | Result |
|--------|--------|
| Evaluation Dataset | Deduplicated Test Set |
| Number of Test Samples | 86 |
| Accuracy on the Deduplicated Test Set | **96.5%** |
| Macro-F1 on the Deduplicated Test Set | **96.2%** |

These results were obtained after removing duplicate samples from the test dataset. The original test split (before dedup, n=102) reports 97.1% accuracy / 97.5% macro-F1 as a secondary reference. Five-seed averages: dedup test acc 96.5% ± 0.0 / macro-F1 97.0% ± 0.6.

---

## Evaluation Results

Evaluated on a **held-out dataset of 493 samples** covering all intent categories. The dataset was not used during ARBERTv2 or Kandil7 training.

### Appointment Intents (ARBERTv2 via Router)

| Intent | Samples | Accuracy | Precision | Recall | F1 | Status |
|--------|---------|----------|-----------|--------|-----|--------|
| `CREATE_APPOINTMENT` | 34 | **100%** | 97.1% | 100% | 98.6% | ✅ Exceeds target |
| `CANCEL_APPOINTMENT` | 32 | **100%** | 100% | 100% | 100% | ✅ Exceeds target |
| `GET_APPOINTMENTS` | 34 | **97.1%** | 97.1% | 97.1% | 97.1% | ✅ Exceeds target |
| **Appointment Overall** | **100** | **99.0%** | **98.1%** | **99.0%** | **98.6%** | ✅ Target: ≥85% acc, ≥81.8% macro-F1 |

### Medication Intents (Rule-Based)

| Intent | Samples | Accuracy | Precision | Recall | F1 | Status |
|--------|---------|----------|-----------|--------|-----|--------|
| `CREATE_MEDICATION_REMINDER` | 37 | **100%** | **97.4%** | **100%** | **98.7%** | ✅ Exceeds target |
| `GET_MEDICATION_SCHEDULE` | 32 | 81.3% | 45.6% | 81.3% | 58.4% | ⚠️ Precision affected by dataset label mismatch* |
| `GET_MEDICATIONS` | 0 | N/A | N/A | N/A | N/A | Not in evaluation dataset |
| `UPDATE_MEDICATION_STATUS` | 0 | N/A | N/A | N/A | N/A | Not in evaluation dataset |

*\*Precision issue root cause: 28/31 samples labeled `MANAGE_MEDICATION` (legacy dataset label, not a SANAD intent) were predicted as `GET_MEDICATION_SCHEDULE` due to shared medication + create/modify keywords. All 4 medication intents pass unit tests on synthetic cases (`test_medication_rules.py`: 8/8 passed).*

### Emergency/SOS

| Intent | Samples | Accuracy | Precision | Recall | F1 | Status |
|--------|---------|----------|-----------|--------|-----|--------|
| `SOS` | 69 | 79.7% | 84.6% | 79.7% | 82.1% | ⚠️ Below 100% STRONG target |
| `CONFIRM_SOS` | 31 | 67.7% | 100% | 67.7% | 80.8% | ⚠️ Below 90% SOFT target |

**Known issues:** Metaphorical STRONG keywords (دوخة, محموم) trigger false SOS; MASSIVE VETO overrides real emergencies (الشرطة, حريق, سرقة).

### Communication (Kandil7 via Router)

| Intent | Samples | Accuracy | Precision | Recall | F1 |
|--------|---------|----------|-----------|--------|-----|
| `CALL_CONTACT` | 60 | 88.3% | 93.0% | 88.3% | 90.6% |
| `SEND_MESSAGE` | 33 | 78.8% | 92.9% | 78.8% | 85.3% |

### Out-of-Scope

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| `OUT_OF_SCOPE` Accuracy | 98.0% | — | ✅ |
| False Positive Rate | **2.0%** | <5% | ✅ |
| False Positives | 2/100 | — | ✅ |

### Per-Category Summary

| Category | Samples | Accuracy | Target | Status |
|----------|---------|----------|--------|--------|
| Appointments (ARBERTv2) | 100 | **99.0%** | ≥85% | ✅ |
| Medication (Rules) | 100* | 63.0%* | ≥80% recall | ⚠️* |
| Emergency/SOS | 100 | 76.0% | 100%/90% | ⚠️ |
| Calls/Messages (Kandil7) | 93 | 85.0% | Baseline | — |
| Out-of-Scope | 100 | **98.0%** | FP <5% | ✅ |
| **Overall** | **493** | **84.2%** | — | — |

*\*Medication category dragged down by 31 `MANAGE_MEDICATION` samples (not a SANAD intent). Excluding those: medication accuracy = 94.6%.*

### Confusion Matrix (Key Intents)

```
Expected \ Predicted    CREATE_APPT  CANCEL_APPT  GET_APPT  CREATE_MED_REM  GET_MED_SCHED  MANAGE_MED  OUT_OF_SCOPE  CALL_CONTACT  SEND_MESSAGE  SOS  CONFIRM_SOS
CREATE_APPOINTMENT          34            0           0            0              0             0             0             0             0      0      0
CANCEL_APPOINTMENT           0           32           0            0              0             0             0             0             0      0      0
GET_APPOINTMENTS             0            0          33            0              0             0             1             0             0      0      0
CREATE_MEDICATION_REMINDER   0            0           0           37              0             0             0             0             0      0      0
GET_MEDICATION_SCHEDULE      0            0           0            0             28             0             2             0             0      0      0
MANAGE_MEDICATION            0            0           0            1             28             0             1             0             0      0      0
OUT_OF_SCOPE                 0            0           1            0              1             0            98             0             0      0      0
SOS                          0            0           0            0              0             0            13             1             0     55      0
CONFIRM_SOS                  0            0           0            0              0             0             2             0             0      8     21
```

---

## Supported Intents

| Category | Intent | Description | Source | Required Slots |
|----------|--------|-------------|--------|----------------|
| **Medication** | `GET_MEDICATIONS` | List user's medications | Rule | — |
| | `GET_MEDICATION_SCHEDULE` | Show medication timing | Rule | — |
| | `CREATE_MEDICATION_REMINDER` | Create reminder/alarm | Rule | `medication_name`, `time` |
| | `UPDATE_MEDICATION_STATUS` | Log taken/skipped dose | Rule | `medication_name`, `dose_status` |
| **Appointments** | `GET_APPOINTMENTS` | List upcoming appointments | ARBERTv2 | — |
| | `CREATE_APPOINTMENT` | Book new appointment | ARBERTv2 | `doctor_name`, `date_time` |
| | `CANCEL_APPOINTMENT` | Cancel appointment | ARBERTv2 | `doctor_name` or `date_time` |
| **Communication** | `CALL_CONTACT` | Call linked contact | Kandil7 + Rules | `contact_name` |
| | `SEND_MESSAGE` | Send internal message | Kandil7 + Rules | `contact_name`, `message_preview` |
| **Emergency** | `SOS` | Immediate medical emergency | SOS Gate | — |
| | `CONFIRM_SOS` | Potential emergency (needs confirmation) | SOS Gate | — |
| **System** | `UNCLEAR` | Ambiguous/low-confidence input | Router | — |
| | `OUT_OF_SCOPE` | Unsupported/non-medical request | VETO + Rules | — |

---

## API Documentation

### Base URL
```
http://localhost:8010        # Local
https://<tunnel>.trycloudflare.com  # Cloudflare Quick Tunnel
```

### Authentication
Bearer Token (optional, configured via `API_KEY` environment variable):
```http
Authorization: Bearer <your-api-key>
Content-Type: application/json
```

---

### 1. Health Check

```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "api_version": "1.0.0",
  "models": {
    "arbertv2": { "model_type": "bert", "num_labels": 60, "device": "cpu" },
    "kandil7": { "model_type": "bert", "num_labels": 10, "device": "cpu" }
  },
  "device": "cpu",
  "uptime_seconds": 123.45
}
```

---

### 2. NLU Understanding

```http
POST /api/v1/nlu/understand
```

**Request:**
```json
{
  "text": "فكرني آخد دواء الضغط الساعة 8 صباحاً",
  "context": {}
}
```

**Response:**
```json
{
  "request_id": "a1b2c3d4",
  "intent": "CREATE_MEDICATION_REMINDER",
  "source": "rule",
  "confidence": null,
  "detail": "medication+alarm",
  "slots": {
    "medication_name": "دواء الضغط",
    "time": "8 صباحاً"
  },
  "missing_slots": [],
  "status": "ready_for_backend",
  "followup_question": null
}
```

**Status Values:**
| Status | Meaning | Backend Action |
|--------|---------|----------------|
| `ready_for_backend` | All required slots present | Execute backend operation |
| `needs_information` | Missing required slots | Ask user `followup_question` |
| `unclear` | Low confidence / ambiguous | Ask user to rephrase |
| `out_of_scope` | Unsupported request | Inform user of capabilities |
| `confirmation_required` | Emergency (SOS) | Confirm before action |

---

### 3. Response Rendering

```http
POST /api/v1/responses/render
```

**Request:**
```json
{
  "intent": "CREATE_MEDICATION_REMINDER",
  "slots": {
    "medication_name": "دواء الضغط",
    "time": "8 صباحاً"
  },
  "backend_result": {
    "status": "success",
    "data": { "reminder_id": "rem_123" }
  }
}
```

**Response:**
```json
{
  "intent": "CREATE_MEDICATION_REMINDER",
  "response": "تم إنشاء تذكير دواء دواء الضغط في 8 صباحاً.",
  "status": "success"
}
```

**Backend Result Status Values:**
| Status | Response Status | Use Case |
|--------|----------------|----------|
| `success` | `success` | Operation completed |
| `failed` | `failed` | Operation failed |
| `not_found` | `not_found` | Resource not found |
| `unavailable` | `unavailable` | Service temporarily down |
| `empty` | `empty` | No data (e.g., empty medication list) |
| `missing_information` | `needs_information` | Backend needs more info |

---

### 4. List Intents

```http
GET /api/v1/intents
```

Returns all 13 intents with categories, required slots, and template previews.

---

## Installation & Setup

### Prerequisites

- **Git** ≥ 2.40
- **Git LFS** ≥ 3.4 (`git lfs install`)
- **Python** 3.11+
- **Model Checkpoints** (downloaded via Git LFS)

### Windows Installation

```powershell
# 1. Clone repository (requires GitHub access to private repo)
git clone https://github.com/SalehHatem2103/model_NLU.git
cd model_NLU

# 2. Download model weights via Git LFS
git lfs pull

# 3. Create virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# 4. Install dependencies
pip install -r requirements-api.txt

# 5. Configure environment
copy .env.example .env
# Edit .env with your API_KEY and settings

# 6. Start API server
python -m uvicorn api.main:app --host 127.0.0.1 --port 8010 --log-level info
```

### Verify Installation

```powershell
# Health check
curl http://127.0.0.1:8010/health

# NLU test
curl -X POST http://127.0.0.1:8010/api/v1/nlu/understand `
  -H "Content-Type: application/json" `
  -d '{"text": "فكرني بالدواء الساعة 8"}'
```

### Environment Variables (`.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `API_KEY` | (empty) | Bearer token for authentication |
| `DEVICE` | `cpu` | Inference device: `cpu` or `cuda` |
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8010` | Server port |
| `WORKERS` | `1` | Uvicorn workers (production) |
| `CORS_ORIGINS` | `*` | Allowed CORS origins |
| `LOG_LEVEL` | `INFO` | Logging level |

See `.env.example` for complete list.

---

## Testing

### Unit Tests (Medication Rules)

```powershell
python -m pytest scripts/tests/test_medication_rules.py -v
```

**Expected:** 8/8 tests passed (covers positive cases, negation, priority, ambiguity rejection).

### API Integration Tests

```powershell
# Requires running API server on http://127.0.0.1:8010
python -m pytest tests/test_api.py -v
```

**Tests cover:** Health endpoint, all 13 intent classifications, slot extraction, response rendering with all backend statuses, intents listing, error handling.

### Full NLU Evaluation (Held-out Dataset)

```powershell
cd tests/nlu_evaluation
python run_router_evaluation.py
```

Generates per-intent metrics and confusion matrix on 493 held-out samples.

---

## Project Structure

```
model_NLU/
├── api/                          # FastAPI application
│   ├── main.py                  # Entry point & endpoints
│   ├── schemas.py               # Pydantic request/response models
│   ├── services.py              # NLU business logic (router wrapper)
│   ├── model_loader.py          # Model loading & inference
│   ├── config.py                # Pydantic settings management
│   └── torchvision_patch.py     # Python 3.15 compatibility patch
├── scripts/                      # Core NLU components
│   ├── nlu_router.py            # Hybrid routing pipeline
│   ├── route_command.py         # Rule-based medication classification
│   ├── response_templates.py    # Arabic response templates + slot extraction
│   ├── sos_gate.py              # Healthcare-only emergency detection
│   └── tests/
│       └── test_medication_rules.py  # 8 unit tests
├── models/                       # Model checkpoints (Git LFS)
│   ├── ARBERTv2_C_inv_freq/     # 60-class MASSIVE fine-tune (~624 MB)
│   └── kandil7_marbert/         # 10-class MARBERT (~624 MB)
├── tests/                        # API integration tests
│   ├── test_api.py              # 30 API endpoint tests
│   └── nlu_evaluation/          # Held-out evaluation (493 samples)
├── docs/                         # Documentation
│   ├── API_CONTRACT.md          # Complete API specification
│   ├── DEPLOYMENT_GUIDE.md      # Docker, Kubernetes, GPU, monitoring
│   ├── BACKEND_INTEGRATION.md   # Backend developer guide
│   ├── evaluation_report.md     # Detailed evaluation metrics
│   ├── nlu_hybrid_architecture.md # Architecture decision record
│   └── nlu_api_contract.md      # API contract (legacy)
├── requirements-api.txt          # Production dependencies
├── requirements.txt              # Development dependencies
├── .env.example                  # Environment template
├── .gitignore
├── .gitattributes                # Git LFS tracking
├── Dockerfile                    # Multi-stage production build
├── start_nlu_tunnel.ps1          # API + Cloudflare tunnel startup
└── README.md
```

---

## Limitations & Future Work

### Current Limitations

| Area | Limitation |
|------|------------|
| **SOS Gate** | Metaphorical STRONG keywords (دوخة, محموم) trigger false positives; MASSIVE VETO overrides real emergencies (الشرطة, حريق) |
| **Medication Evaluation** | `GET_MEDICATIONS` and `UPDATE_MEDICATION_STATUS` absent from held-out dataset; `MANAGE_MEDICATION` legacy label inflates error rate |
| **Dialect Coverage** | Optimized for Egyptian Arabic; other dialects may have lower accuracy |
| **ASR Robustness** | No explicit handling of transcription errors (e.g., homophones, missing diacritics) |
| **Kandil7 Standalone Metrics** | 96.5% accuracy / 96.2% macro-F1 on deduplicated test set (n=86, seed 0, primary); 97.1% accuracy / 97.5% macro-F1 on original test split (n=102, secondary) |

### Planned Improvements

- [ ] Add metaphorical exclusion patterns to SOS Gate
- [ ] Review and prune VETO list for emergency phrases
- [ ] Extend evaluation dataset with `GET_MEDICATIONS` / `UPDATE_MEDICATION_STATUS` samples
- [ ] Map legacy `MANAGE_MEDICATION` labels in evaluation script for fair comparison
- [ ] Publish reproducible evaluation reports with fixed seeds and dataset splits
- [ ] Explore Arabic dialect augmentation for improved coverage
- [ ] Add ASR error simulation to evaluation pipeline

---

## License

Internal use only — SANAD Project.

---

## Contact

NLU Team — SANAD Project