# SANAD NLU API — Backend Integration Guide

> **Version:** 1.0.0  
> **Last Updated:** 2025-12-12  
> **API Base URL:** `https://YOUR_TUNNEL_URL.trycloudflare.com` (changes on each tunnel restart)

---

## 1. Quick Start

```python
import requests

# Configuration
BASE_URL = "https://YOUR_TUNNEL_URL.trycloudflare.com"  # Update when tunnel restarts
API_KEY = "your-secret-api-key"  # Set in .env on API server

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}
```

---

## 2. Authentication

- **Method:** Bearer Token (HTTP Header)
- **Header:** `Authorization: Bearer <API_KEY>`
- **Source:** `API_KEY` environment variable on API server
- **Default:** Disabled (empty `API_KEY` allows all requests)

> **Security:** Generate a strong key: `openssl rand -hex 32`  
> Set in `.env`: `API_KEY=your-generated-key`

---

## 3. Endpoints

### 3.1 Health Check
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
- `status`: `healthy` (both models loaded) or `degraded` (models not ready)

---

### 3.2 NLU Understanding
```http
POST /api/v1/nlu/understand
```
**Request:**
```json
{
  "text": "فكرني آخد الدوا بنادول الساعة 8",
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
    "medication_name": "بنادول",
    "time": "8"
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

### 3.3 Response Rendering
```http
POST /api/v1/responses/render
```
**Request:**
```json
{
  "intent": "CREATE_MEDICATION_REMINDER",
  "slots": {
    "medication_name": "بنادول",
    "time": "8"
  },
  "backend_result": {
    "status": "success",
    "data": { "reminder_id": "123" }
  }
}
```

**Response:**
```json
{
  "intent": "CREATE_MEDICATION_REMINDER",
  "response": "تم إنشاء تذكير دواء بنادول في 8.",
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

## 4. Supported Intents (13)

| Category | Intent | Description | Required Slots |
|----------|--------|-------------|----------------|
| **Medication** | `GET_MEDICATIONS` | List user's medications | — |
| | `GET_MEDICATION_SCHEDULE` | Show medication times | — |
| | `CREATE_MEDICATION_REMINDER` | Create reminder/alarm | `medication_name`, `time` |
| | `UPDATE_MEDICATION_STATUS` | Log taken/skipped dose | `medication_name`, `dose_status` |
| **Appointments** | `GET_APPOINTMENTS` | List upcoming appointments | — |
| | `CREATE_APPOINTMENT` | Book appointment | `doctor_name`, `date_time` |
| | `CANCEL_APPOINTMENT` | Cancel appointment | `doctor_name` or `date_time` |
| **Communication** | `CALL_CONTACT` | Call a contact | `contact_name` |
| | `SEND_MESSAGE` | Send WhatsApp/SMS | `contact_name`, `message_preview` |
| **Emergency** | `SOS` | Emergency activation | — |
| | `CONFIRM_SOS` | Confirm emergency action | — |
| **System** | `UNCLEAR` | Could not understand | — |
| | `OUT_OF_SCOPE` | Unsupported request | — |

---

## 5. Integration Flow

```
User sends Arabic text
        │
        ▼
POST /api/v1/nlu/understand
        │
        ▼
Check response.status
        │
        ├── ready_for_backend ──▶ Execute backend operation
        │                              │
        │                              ▼
        │                    POST /api/v1/responses/render
        │                    (with backend_result)
        │                              │
        │                              ▼
        │                    Return Arabic response to user
        │
        ├── needs_information ──▶ Ask user followup_question
        │                              │
        │                              ▼
        │                    User provides missing info
        │                              │
        │                              ▼
        │                    Repeat from start
        │
        ├── unclear ──▶ Ask user to rephrase
        │
        ├── out_of_scope ──▶ Show supported capabilities
        │
        └── confirmation_required ──▶ Confirm emergency action
                                      │
                                      ▼
                              POST /api/v1/nlu/understand (with "نعم")
                                      │
                                      ▼
                              Execute emergency action
```

---

## 6. Complete Python Example

```python
import requests
import json

BASE_URL = "https://YOUR_TUNNEL_URL.trycloudflare.com"
API_KEY = "your-secret-api-key"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

def understand(text: str) -> dict:
    """Call NLU understanding endpoint."""
    response = requests.post(
        f"{BASE_URL}/api/v1/nlu/understand",
        json={"text": text},
        headers=headers,
        timeout=30
    )
    response.raise_for_status()
    return response.json()

def render(intent: str, slots: dict, backend_result: dict) -> dict:
    """Call response rendering endpoint."""
    response = requests.post(
        f"{BASE_URL}/api/v1/responses/render",
        json={
            "intent": intent,
            "slots": slots,
            "backend_result": backend_result
        },
        headers=headers,
        timeout=30
    )
    response.raise_for_status()
    return response.json()

def process_user_message(text: str) -> str:
    """Complete flow: understand → backend → render."""
    
    # 1. Understand
    nlu = understand(text)
    
    # 2. Handle based on status
    if nlu["status"] == "ready_for_backend":
        # Execute your backend logic here
        # Example: create_medication_reminder(nlu["slots"])
        backend_result = {
            "status": "success",
            "data": {"reminder_id": "rem_123"}
        }
        
        # 3. Render response
        rendered = render(nlu["intent"], nlu["slots"], backend_result)
        return rendered["response"]
    
    elif nlu["status"] == "needs_information":
        return nlu["followup_question"] or "محتاج معلومات إضافية."
    
    elif nlu["status"] == "unclear":
        return "لم أفهم، ممكن تعيد الجملة؟"
    
    elif nlu["status"] == "out_of_scope":
        return "أنا مساعد صحي، أقدر أساعدك في: الأدوية، المواعيد، الرسائل، والطوارئ."
    
    elif nlu["status"] == "confirmation_required":
        return nlu["followup_question"] or "تأكيد الإجراء؟"
    
    return "حدث خطأ غير متوقع."

# Usage
if __name__ == "__main__":
    # Test
    user_text = "فكرني آخد الدوا بنادول الساعة 8"
    response = process_user_message(user_text)
    print(f"User: {user_text}")
    print(f"Bot:  {response}")
```

---

## 7. Error Handling

| HTTP Status | Cause | Action |
|-------------|-------|--------|
| `200` | Success | Process response |
| `400` | Invalid request body | Check JSON format |
| `401` | Invalid/missing API key | Verify `Authorization` header |
| `422` | Validation error | Check required fields |
| `503` | Models not loaded | Retry after few seconds |
| `500` | Internal server error | Log and retry |

**Error Response Format:**
```json
{
  "error": "Invalid API key",
  "error_code": "HTTP_401",
  "request_id": "a1b2c3d4"
}
```

---

## 8. Updating Base URL (Tunnel Restart)

Cloudflare Quick Tunnel URLs are **temporary** and change on each restart.

### Option 1: Manual Update
1. Run `start_nlu_tunnel.ps1`
2. Copy new URL from output
3. Update `BASE_URL` in your backend config

### Option 2: Dynamic Discovery (Recommended)
```python
import requests

def get_current_tunnel_url() -> str:
    """Fetch current tunnel URL from API server."""
    # If you have a fixed internal endpoint for tunnel info
    # Or store URL in shared config (Redis, database, file)
    pass

# Or use environment variable updated by deployment script
BASE_URL = os.getenv("SANAD_NLU_API_URL", "https://fallback.trycloudflare.com")
```

### Option 3: Named Tunnel (Production)
For production, use [Cloudflare Named Tunnels](https://developers.cloudflare.com/cloudflare-one/connections/connect-apps/) with a fixed hostname (requires Cloudflare account + domain).

---

## 9. Testing Checklist

Before going live, verify:

- [ ] Health endpoint returns `status: "healthy"`
- [ ] All 13 intents classify correctly
- [ ] Slot extraction works for medication/appointment/communication
- [ ] `needs_information` flow works (missing slots → followup)
- [ ] `ready_for_backend` → backend executes → render returns Arabic
- [ ] All `backend_result.status` values render correctly
- [ ] Authentication rejects invalid keys (if API_KEY set)
- [ ] CORS allows your frontend origin
- [ ] Request timeouts handled (30s recommended)

---

## 10. Support

- **API Contract:** `docs/API_CONTRACT.md`
- **Deployment Guide:** `docs/DEPLOYMENT_GUIDE.md`
- **Architecture:** `docs/nlu_hybrid_architecture.md`

For issues, check API logs (`/docs` for interactive testing).