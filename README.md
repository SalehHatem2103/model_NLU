# SANAD NLU API

**Hybrid Arabic NLU for Healthcare Assistant**

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com)
[![Transformers](https://img.shields.io/badge/Transformers-4.46-orange.svg)](https://huggingface.co/docs/transformers)

---

## Overview

SANAD NLU API is an independent Natural Language Understanding service for the SANAD Arabic healthcare assistant. It uses a **hybrid architecture** combining:

| Component | Model | Intents |
|-----------|-------|---------|
| **ARBERTv2** | Fine-tuned 60-class MASSIVE (85% acc, 81.8% macro-F1) | Appointments: `GET_APPOINTMENTS`, `CREATE_APPOINTMENT`, `CANCEL_APPOINTMENT` |
| **Rule-Based** | Heuristic Arabic patterns | Medications: `GET_MEDICATIONS`, `GET_MEDICATION_SCHEDULE`, `CREATE_MEDICATION_REMINDER`, `UPDATE_MEDICATION_STATUS` |
| **Kandil7** | 7-class MARBERT | Communication: `CALL_CONTACT`, `SEND_MESSAGE` |
| **SOS Gate** | Keyword-based | Emergency: `SOS`, `CONFIRM_SOS` |
| **VETO** | Out-of-scope filter | `OUT_OF_SCOPE`, `UNCLEAR` |

**Key Principle:** All model inference runs on the API server. The Backend only consumes structured JSON — no model downloads required.

---

## Quick Start

### Prerequisites
- Python 3.11+
- Model checkpoints in `models/`

### Installation

```bash
# Clone repository
git clone https://github.com/SalehHatem2103/model_NLU.git
cd model_NLU

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements-api.txt

# Configure environment
cp .env.example .env
# Edit .env with your API_KEY and settings
```

### Run Server

```bash
# Development
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Production
uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Test API

```bash
# Health check
curl http://localhost:8000/health

# NLU Understanding
curl -X POST http://localhost:8000/api/v1/nlu/understand \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key" \
  -d '{"text": "فكرني بدواء الضغط الساعة 8"}'

# Response Rendering
curl -X POST http://localhost:8000/api/v1/responses/render \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key" \
  -d '{
    "intent": "CREATE_MEDICATION_REMINDER",
    "slots": {"medication_name": "دواء الضغط", "time": "8 صباحاً"},
    "backend_result": {"status": "success"}
  }'
```

### Docker

```bash
# Build
docker build -t sanad-nlu-api .

# Run
docker run -d -p 8000:8000 \
  -e API_KEY=your-key \
  -v $(pwd)/models:/app/models:ro \
  sanad-nlu-api
```

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health & model status |
| `/api/v1/nlu/understand` | POST | Intent classification + slot extraction |
| `/api/v1/responses/render` | POST | Generate Arabic response from backend result |
| `/api/v1/intents` | GET | List all supported intents |
| `/docs` | GET | Swagger UI documentation |
| `/redoc` | GET | ReDoc documentation |

---

## Supported Intents (13 Total)

### Medication (Rule-Based)
- `GET_MEDICATIONS` — List medications
- `GET_MEDICATION_SCHEDULE` — Get medication timing
- `CREATE_MEDICATION_REMINDER` — Create reminder
- `UPDATE_MEDICATION_STATUS` — Report taken/skipped dose
- `MANAGE_MEDICATION` — Legacy (add/edit/delete)

### Appointments (ARBERTv2)
- `GET_APPOINTMENTS` — List appointments
- `CREATE_APPOINTMENT` — Book appointment
- `CANCEL_APPOINTMENT` — Cancel appointment

### Communication (Kandil7 + Rules)
- `CALL_CONTACT` — Make phone call
- `SEND_MESSAGE` — Send internal message

### Emergency (SOS Gate)
- `SOS` — Immediate emergency
- `CONFIRM_SOS` — Potential emergency (needs confirmation)

### System
- `UNCLEAR` — Ambiguous input
- `OUT_OF_SCOPE` — Unsupported request

---

## Integration Flow

```
Mobile App → Backend → NLU API (/understand)
                    ↓
            Backend executes operation
                    ↓
            Backend → NLU API (/render)
                    ↓
            Arabic response → Mobile App
```

---

## Project Structure

```
model_NLU/
├── api/                    # FastAPI application
│   ├── main.py            # Entry point & endpoints
│   ├── schemas.py         # Pydantic request/response models
│   ├── services.py        # NLU business logic
│   ├── model_loader.py    # Model loading & inference
│   └── config.py          # Configuration
├── scripts/                # Core NLU components (reused)
│   ├── nlu_router.py      # Hybrid routing pipeline
│   ├── route_command.py   # Rule-based medication classification
│   ├── response_templates.py  # Arabic response templates
│   └── sos_gate.py        # Emergency detection
├── models/                 # Model checkpoints (not in git)
│   ├── ARBERTv2_C_inv_freq/
│   └── kandil7_marbert/
├── tests/
│   └── test_api.py        # API tests
├── docs/
│   ├── API_CONTRACT.md    # Complete API specification
│   └── DEPLOYMENT_GUIDE.md # Deployment instructions
├── requirements-api.txt
├── .env.example
├── .gitignore
├── Dockerfile
└── README.md
```

---

## Documentation

- [API Contract](docs/API_CONTRACT.md) — Complete JSON schemas, workflows, error codes
- [Deployment Guide](docs/DEPLOYMENT_GUIDE.md) — Docker, Kubernetes, GPU, monitoring
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

---

## Testing

```bash
# Run API tests
pytest tests/test_api.py -v

# Run with coverage
pytest tests/test_api.py --cov=api --cov-report=html
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `API_KEY` | (empty) | API authentication key |
| `DEVICE` | `cpu` | Inference device: `cpu` or `cuda` |
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8000` | Server port |
| `WORKERS` | `1` | Uvicorn workers |
| `CORS_ORIGINS` | `*` | Allowed CORS origins |
| `LOG_LEVEL` | `INFO` | Logging level |

See `.env.example` for complete list.

---

## Model Checkpoints

Models are **not included in git**. Place them in `models/`:

```
models/
├── ARBERTv2_C_inv_freq/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── tokenizer_config.json
└── kandil7_marbert/
    ├── config.json
    ├── model.safetensors
    ├── tokenizer.json
    └── tokenizer_config.json
```

For production, use private model registry or persistent volumes.

---

## License

Internal use only — SANAD project.

---

## Contact

NLU Team — SANAD Project