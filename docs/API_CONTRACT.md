# SANAD NLU API Contract

**Version:** 1.0.0
**Last Updated:** 2026-12-12

---

## Overview

The SANAD NLU API provides Arabic natural language understanding for the SANAD healthcare assistant. It uses a hybrid architecture combining:

- **ARBERTv2** (60-class MASSIVE) for appointment intents
- **Rule-based classification** for medication intents
- **Kandil7** (7-class) for communication/emergency intents
- **SOS Gate** for emergency detection
- **VETO** for out-of-scope filtering

All model inference runs on the API server. The Backend only consumes the structured JSON output.

---

## Base URL

```
Production: https://api.sanad.example.com
Staging:    https://api-staging.sanad.example.com
Local:      http://localhost:8000
```

---

## Authentication

All endpoints (except `/health` and `/`) require API key authentication.

**Header:** `X-API-Key: <your-api-key>`

Generate a key with: `openssl rand -hex 32`

---

## Endpoints

### 1. Health Check

**GET** `/health`

Returns API and model status.

#### Response (200 OK)
```json
{
  "status": "healthy",
  "api_version": "1.0.0",
  "models": {
    "arbertv2": {
      "model_type": "bert",
      "num_labels": 60,
      "device": "cpu"
    },
    "kandil7": {
      "model_type": "bert",
      "num_labels": 7,
      "device": "cpu"
    }
  },
  "device": "cpu",
  "uptime_seconds": 3600.5
}
```

#### Status Values
- `healthy` - All models loaded and ready
- `degraded` - One or more models failed to load

---

### 2. NLU Understanding

**POST** `/api/v1/nlu/understand`

Classify Arabic text and extract structured information.

#### Request
```json
{
  "text": "فكرني بدواء الضغط الساعة 8 صباحاً",
  "context": {}
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `text` | string | Yes | Arabic user input (1-1000 chars) |
| `context` | object | No | Optional conversation context |

#### Response (200 OK)
```json
{
  "request_id": "a1b2c3d4",
  "intent": "CREATE_MEDICATION_REMINDER",
  "source": "rule",
  "confidence": null,
  "detail": "medication+remind",
  "slots": {
    "medication_name": "دواء الضغط",
    "time": "8 صباحاً"
  },
  "missing_slots": ["frequency_text"],
  "status": "needs_information",
  "followup_question": "ما اسم الدواء وموعد التذكير؟"
}
```

#### Response Fields

| Field | Type | Description |
|-------|------|-------------|
| `request_id` | string | Unique request identifier for tracing |
| `intent` | string | Classified SANAD intent (see [Intent List](#supported-intents)) |
| `source` | string | Classification source: `rule`, `massive`, `kandil7`, `gate`, `veto`, `none` |
| `confidence` | float/null | Model confidence (0-1), null for rule-based |
| `detail` | string | Internal classification detail |
| `slots` | object | Extracted entities/slots |
| `missing_slots` | string[] | Required slots not found in input |
| `status` | enum | Processing status (see below) |
| `followup_question` | string/null | Arabic follow-up if information missing |

#### Status Values

| Status | Meaning | Backend Action |
|--------|---------|----------------|
| `ready_for_backend` | All required info present | Execute backend operation |
| `needs_information` | Required slots missing | Ask user `followup_question` |
| `unclear` | Input ambiguous | Ask user to rephrase |
| `out_of_scope` | Unsupported request | Inform user of capabilities |
| `confirmation_required` | Emergency needs confirmation | Ask user to confirm (SOS) |

#### Error Responses

| Status | Code | Description |
|--------|------|-------------|
| 400 | VALIDATION_ERROR | Invalid request format |
| 401 | UNAUTHORIZED | Invalid/missing API key |
| 503 | SERVICE_UNAVAILABLE | Models not loaded |
| 500 | INTERNAL_ERROR | Processing failed |

---

### 3. Response Rendering

**POST** `/api/v1/responses/render`

Generate final Arabic response using deterministic templates and actual backend result.

#### Request
```json
{
  "intent": "CREATE_MEDICATION_REMINDER",
  "slots": {
    "medication_name": "دواء الضغط",
    "time": "8 صباحاً",
    "frequency_text": "يومياً"
  },
  "backend_result": {
    "status": "success",
    "data": {
      "reminder_id": "REM-12345"
    }
  }
}
```

#### Request Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `intent` | string | Yes | SANAD intent from `/understand` |
| `slots` | object | Yes | Combined NLU slots + backend-resolved entities |
| `backend_result` | object | Yes | Actual backend operation result |

#### Backend Result Object

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `status` | enum | Yes | Operation result (see below) |
| `data` | object | No | Backend response data |
| `error_code` | string | No | Error code if failed |
| `error_message` | string | No | Human-readable error |
| `medication_name` | string | No | For not_found responses |
| `doctor_name` | string | No | For not_found responses |
| `date_time` | string | No | For not_found responses |
| `contact_name` | string | No | For not_found responses |
| `alternative_time` | string | No | For alternative_proposed |
| `alternative_doctor` | string | No | For alternative_proposed |

#### Backend Result Status Values

| Status | Meaning |
|--------|---------|
| `success` | Operation completed successfully |
| `failed` | Operation failed (generic error) |
| `not_found` | Referenced entity not found |
| `unavailable` | Resource unavailable (e.g., doctor booked) |
| `empty` | Query returned no results |
| `missing_information` | Backend needs more info |
| `alternative_proposed` | Alternative available (appointments) |

#### Response (200 OK)
```json
{
  "intent": "CREATE_MEDICATION_REMINDER",
  "response": "تم إنشاء تذكير دواء دواء الضغط في 8 صباحاً. يومياً.",
  "status": "success"
}
```

#### Response Fields

| Field | Type | Description |
|-------|------|-------------|
| `intent` | string | SANAD intent |
| `response` | string | Final Arabic response text |
| `status` | string | Response status mirroring backend_result.status |

---

### 4. List Supported Intents

**GET** `/api/v1/intents`

Returns all supported intents with their schemas.

#### Response (200 OK)
```json
{
  "intents": [
    {
      "intent": "GET_MEDICATIONS",
      "category": "medication",
      "has_template": true,
      "required_slots": ["medication_list"],
      "optional_slots": [],
      "has_followup": true,
      "followup_question": "عايز تشوف قائمة أدويتك؟",
      "template_preview": "دي قائمة أدويتك المسجلة عندنا: {medication_list}"
    }
  ]
}
```

---

## Supported Intents

### Medication Management

| Intent | Description | Required Slots | Source |
|--------|-------------|----------------|--------|
| `GET_MEDICATIONS` | List all medications | `medication_list` (from backend) | rule |
| `GET_MEDICATION_SCHEDULE` | Get medication schedule | `medication_list` (from backend) | rule |
| `CREATE_MEDICATION_REMINDER` | Create medication reminder | `medication_name`, `time` | rule |
| `UPDATE_MEDICATION_STATUS` | Report taken/skipped dose | `medication_name`, `dose_status` | rule |
| `MANAGE_MEDICATION` | Legacy: add/edit/delete | `action`, `medication_name` | rule |

### Appointments

| Intent | Description | Required Slots | Source |
|--------|-------------|----------------|--------|
| `GET_APPOINTMENTS` | List appointments | (none) | massive |
| `CREATE_APPOINTMENT` | Book appointment | `doctor_name`, `date_time` | massive |
| `CANCEL_APPOINTMENT` | Cancel appointment | `doctor_name`, `date_time` | massive |

### Communication

| Intent | Description | Required Slots | Source |
|--------|-------------|----------------|--------|
| `CALL_CONTACT` | Make phone call | `contact_name` | kandil7/rule |
| `SEND_MESSAGE` | Send internal message | `contact_name`, `message_preview` | kandil7/rule |

### Emergency

| Intent | Description | Required Slots | Source |
|--------|-------------|----------------|--------|
| `SOS` | Immediate emergency | (none) | gate |
| `CONFIRM_SOS` | Potential emergency | (none) | gate/kandil7 |

### System

| Intent | Description | Required Slots | Source |
|--------|-------------|----------------|--------|
| `UNCLEAR` | Ambiguous input | (none) | massive |
| `OUT_OF_SCOPE` | Unsupported request | (none) | veto/rule |

---

## Slot Definitions

### Medication Slots
| Slot | Type | Description |
|------|------|-------------|
| `medication_name` | string | Name of medication (e.g., "دواء الضغط") |
| `time` | string | Time for reminder (e.g., "8 صباحاً", "بكرة") |
| `frequency_text` | string | Frequency (e.g., "يومياً", "أسبوعياً") |
| `dosage` | string | Dosage amount (e.g., "10mg") |
| `dose_status` | enum | `taken` or `skipped` |
| `details` | string | Additional details (e.g., "الجرعة الصباحية") |
| `time_ref` | string | Relative time reference |
| `medication_list` | array | Backend-provided medication list |

### Appointment Slots
| Slot | Type | Description |
|------|------|-------------|
| `doctor_name` | string | Doctor name (e.g., "د. أحمد") |
| `date_time` | string | Date/time (e.g., "بكرة 10 الصبح") |
| `location_text` | string | Location (e.g., "في عيادة القلب") |
| `specialty` | string | Medical specialty |
| `notes` | string | Additional notes |
| `appointments_list` | array | Backend-provided appointments |
| `no_appointments_text` | string | Custom empty message |
| `date_filter` | string | Date filter for queries |

### Communication Slots
| Slot | Type | Description |
|------|------|-------------|
| `contact_name` | string | Contact name (e.g., "ابني أحمد") |
| `phone_number` | string | Phone number |
| `relationship` | string | Relationship (e.g., "ابن") |
| `message_preview` | string | Message preview (max 50 chars) |
| `full_message` | string | Full message text |

### Emergency Slots
| Slot | Type | Description |
|------|------|-------------|
| `emergency_number` | string | Emergency number (default: "123") |
| `location` | string | Current location |
| `emergency_contacts` | string | Emergency contacts list |

---

## Integration Flow

```
Mobile App
    │
    ▼
Backend (Your Server)
    │
    ├── POST /api/v1/nlu/understand ──────────► NLU API
    │         { "text": "فكرني بالدواء" }       │
    │                                           │
    │         { intent, slots, status,          │
    │           missing_slots, followup }       │
    │◄──────────────────────────────────────────┤
    │
    ├── If status == "needs_information":      │
    │     Return followup_question to user     │
    │                                           │
    ├── If status == "ready_for_backend":      │
    │     Execute backend operation            │
    │                                           │
    ├── POST /api/v1/responses/render ───────► NLU API
    │         { intent, slots,                 │
    │           backend_result }               │
    │                                           │
    │         { response, status }             │
    │◄──────────────────────────────────────────┤
    │
    ▼
Return final Arabic response to Mobile App
```

---

## Example Workflows

### 1. Create Medication Reminder (Complete)

**User:** "فكرني بدواء الضغط الساعة 8 الصبح"

**Step 1 - Understand:**
```json
POST /api/v1/nlu/understand
{ "text": "فكرني بدواء الضغط الساعة 8 الصبح" }

Response:
{
  "intent": "CREATE_MEDICATION_REMINDER",
  "slots": { "medication_name": "دواء الضغط", "time": "8 الصبح" },
  "missing_slots": ["frequency_text"],
  "status": "needs_information",
  "followup_question": "ما اسم الدواء وموعد التذكير؟"
}
```

**Step 2 - Backend asks user for frequency**
**User:** "يومياً"

**Step 3 - Backend creates reminder, gets result**
```json
POST /api/v1/responses/render
{
  "intent": "CREATE_MEDICATION_REMINDER",
  "slots": {
    "medication_name": "دواء الضغط",
    "time": "8 الصبح",
    "frequency_text": "يومياً"
  },
  "backend_result": { "status": "success", "data": { "reminder_id": "REM-123" } }
}

Response:
{
  "intent": "CREATE_MEDICATION_REMINDER",
  "response": "تم إنشاء تذكير دواء دواء الضغط في 8 الصبح. يومياً.",
  "status": "success"
}
```

### 2. Send Message (Backend Resolves Contact)

**User:** "ابعت للدكتور أحمد إني هاجي بكرة"

**Step 1 - Understand:**
```json
{
  "intent": "SEND_MESSAGE",
  "slots": { "contact_name": "الدكتور أحمد", "message_preview": "إني هاجي بكرة" },
  "status": "ready_for_backend"
}
```

**Step 2 - Backend resolves "الدكتور أحمد" to actual contact ID, sends message**
```json
POST /api/v1/responses/render
{
  "intent": "SEND_MESSAGE",
  "slots": {
    "contact_name": "د. أحمد علي",
    "message_preview": "إني هاجي بكرة"
  },
  "backend_result": { "status": "success", "data": { "message_id": "MSG-456" } }
}

Response:
{
  "response": "تم إرسال رسالتك إلى د. أحمد علي: \"إني هاجي بكرة\"",
  "status": "success"
}
```

### 3. Appointment Not Available

**User:** "احجز عند دكتور أحمد بكرة 10"

**Step 1 - Understand:** `CREATE_APPOINTMENT`, status `ready_for_backend`

**Step 2 - Backend checks availability, finds conflict**
```json
POST /api/v1/responses/render
{
  "intent": "CREATE_APPOINTMENT",
  "slots": { "doctor_name": "د. أحمد", "date_time": "بكرة 10" },
  "backend_result": { "status": "unavailable" }
}

Response:
{
  "response": "عذراً، الدكتور د. أحمد غير متاح في بكرة 10.",
  "status": "unavailable"
}
```

### 4. SOS Emergency

**User:** "الحقني مش قادر اتنفس"

**Step 1 - Understand:** `SOS`, status `ready_for_backend`

**Step 2 - Backend triggers emergency protocol**
```json
POST /api/v1/responses/render
{
  "intent": "SOS",
  "slots": {},
  "backend_result": { "status": "success", "emergency_number": "123" }
}

Response:
{
  "response": "تم تفعيل وضع الطوارئ. جاري الاتصال بالطوارئ (123) وإرسال موقعك لجهات الاتصال المحددة.",
  "status": "success"
}
```

---

## Error Handling

All endpoints return consistent error format:

```json
{
  "error": "Human readable error message",
  "error_code": "ERROR_CODE",
  "request_id": "a1b2c3d4"
}
```

### Common Error Codes

| Code | HTTP Status | Description |
|------|-------------|-------------|
| `VALIDATION_ERROR` | 400 | Request body validation failed |
| `UNAUTHORIZED` | 401 | Invalid or missing API key |
| `SERVICE_UNAVAILABLE` | 503 | Models not loaded |
| `INTERNAL_ERROR` | 500 | Unexpected server error |
| `INVALID_INTENT` | 400 | Unknown intent in render request |

---

## Rate Limits

| Tier | Requests/Minute | Burst |
|------|-----------------|-------|
| Default | 60 | 10 |
| Production | Configure per deployment | - |

Rate limit headers:
- `X-RateLimit-Limit`
- `X-RateLimit-Remaining`
- `X-RateLimit-Reset`

---

## Timeouts

| Operation | Timeout |
|-----------|---------|
| Model Inference | 5 seconds |
| Request Processing | 30 seconds |
| Health Check | 5 seconds |

---

## Deployment Notes

### Model Storage
Models are loaded from local filesystem at startup:
- `./models/ARBERTv2_C_inv_freq` (ARBERTv2 60-class)
- `./models/kandil7_marbert` (Kandil7 7-class)

For production, use:
- Persistent volume mounts
- Private model registry (Hugging Face private repo, S3, etc.)
- Init container to download models on pod startup

### Resource Requirements
| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | 2 cores | 4+ cores |
| RAM | 4 GB | 8+ GB |
| Disk | 5 GB | 10+ GB |
| GPU | Optional | 1x GPU (for lower latency) |

### Environment Variables
See `.env.example` for all configurable options.

---

## Changelog

| Version | Date | Changes |
|---------|------|---------|
| 1.0.0 | 2026-12-12 | Initial release |

---

## Support

For integration questions, contact the NLU team.
API documentation available at `/docs` (Swagger UI) and `/redoc` (ReDoc).