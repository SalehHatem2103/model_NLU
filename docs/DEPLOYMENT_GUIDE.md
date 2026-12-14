# SANAD NLU API Deployment Guide

---

## Prerequisites

- Docker 24+ and Docker Compose 2+
- Or Python 3.11+ with pip
- Model checkpoints available at:
  - `models/ARBERTv2_C_inv_freq/`
  - `models/kandil7_marbert/`
- Minimum 4GB RAM (8GB recommended for both models)
- 5GB+ disk space for models and dependencies

---

## Option 1: Docker Deployment (Recommended)

### 1. Build Image

```bash
# From project root
docker build -t sanad-nlu-api:latest .
```

### 2. Run Container

```bash
docker run -d \
  --name sanad-nlu-api \
  -p 8010:8010 \
  -e API_KEY="your-secure-api-key-here" \
  -e DEVICE=cpu \
  -e LOG_LEVEL=INFO \
  -v $(pwd)/models:/app/models:ro \
  sanad-nlu-api:latest
```

### 3. Verify

```bash
curl http://localhost:8010/health
```

Expected response:
```json
{
  "status": "healthy",
  "api_version": "1.0.0",
  "models": { ... },
  "device": "cpu",
  "uptime_seconds": 5.2
}
```

---

## Option 2: Direct Python Deployment

### 1. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements-api.txt
```

### 3. Set Environment Variables

```bash
cp .env.example .env
# Edit .env with your settings
```

Required variables:
```bash
API_KEY=your-secure-api-key-here
DEVICE=cpu  # or cuda if GPU available
```

### 4. Run Server

```bash
# Development (with auto-reload)
uvicorn api.main:app --host 0.0.0.0 --port 8010 --reload

# Production
uvicorn api.main:app --host 0.0.0.0 --port 8010 --workers 4
```

### 5. Verify

```bash
curl http://localhost:8010/health
```

---

## Option 3: Docker Compose (Production)

### docker-compose.yml

```yaml
version: '3.8'

services:
  nlu-api:
    build: .
    container_name: sanad-nlu-api
    ports:
      - "8010:8010"
    environment:
      - API_KEY=${API_KEY}
      - DEVICE=cpu
      - LOG_LEVEL=INFO
      - WORKERS=4
    volumes:
      - ./models:/app/models:ro
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "python", "-c", "import requests; requests.get('http://localhost:8010/health', timeout=5)"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 60s
    deploy:
      resources:
        limits:
          memory: 8G
        reservations:
          memory: 4G

  # Optional: Reverse proxy with SSL
  # nginx:
  #   image: nginx:alpine
  #   ports:
  #     - "443:443"
  #     - "80:80"
  #   volumes:
  #     - ./nginx.conf:/etc/nginx/nginx.conf:ro
  #     - ./ssl:/etc/nginx/ssl:ro
  #   depends_on:
  #     - nlu-api
```

### Deploy

```bash
# Set environment variable
export API_KEY=$(openssl rand -hex 32)

# Start services
docker compose up -d

# View logs
docker compose logs -f nlu-api

# Check health
curl http://localhost:8010/health
```

---

## Model Storage Options

### Option A: Local Volume (Simple)
Mount model directory as read-only volume (shown above).

### Option B: Private Hugging Face Repository

1. Create private repo on Hugging Face
2. Upload model checkpoints:
   ```bash
   huggingface-cli upload your-org/sanad-arbertv2 ./models/ARBERTv2_C_inv_freq
   huggingface-cli upload your-org/sanad-kandil7 ./models/kandil7_marbert
   ```
3. Set environment variables:
   ```bash
   HF_TOKEN=your-hf-token
   ARBERTv2_REPO=your-org/sanad-arbertv2
   KANDIL7_REPO=your-org/sanad-kandil7
   ```
4. Modify `model_loader.py` to download on startup using `huggingface_hub`.

### Option C: Cloud Storage (S3/GCS/Azure Blob)

1. Upload models to private bucket
2. Use init container or startup script to download
3. Mount downloaded models to `/app/models`

---

## GPU Support

### Docker with GPU

```bash
docker run -d \
  --gpus all \
  -p 8010:8010 \
  -e DEVICE=cuda \
  -v $(pwd)/models:/app/models:ro \
  sanad-nlu-api:latest
```

### Requirements
- NVIDIA Container Toolkit installed
- CUDA-compatible GPU with 6GB+ VRAM
- PyTorch CUDA build (modify requirements-api.txt)

---

## Reverse Proxy (NGINX)

### nginx.conf

```nginx
events {
    worker_connections 1024;
}

http {
    upstream nlu_api {
        server nlu-api:8010;
    }

    server {
        listen 80;
        server_name api.sanad.example.com;
        return 301 https://$server_name$request_uri;
    }

    server {
        listen 443 ssl http2;
        server_name api.sanad.example.com;

        ssl_certificate /etc/nginx/ssl/fullchain.pem;
        ssl_certificate_key /etc/nginx/ssl/privkey.pem;

        # Security headers
        add_header X-Frame-Options DENY;
        add_header X-Content-Type-Options nosniff;
        add_header X-XSS-Protection "1; mode=block";

        location / {
            proxy_pass http://nlu_api;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
            proxy_read_timeout 60s;
            proxy_send_timeout 60s;
        }

        # Rate limiting
        limit_req_zone $binary_remote_addr zone=api:10m rate=60r/m;
        limit_req zone=api burst=10 nodelay;
    }
}
```

---

## Kubernetes Deployment

### deployment.yaml

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: sanad-nlu-api
  labels:
    app: sanad-nlu-api
spec:
  replicas: 2
  selector:
    matchLabels:
      app: sanad-nlu-api
  template:
    metadata:
      labels:
        app: sanad-nlu-api
    spec:
      containers:
      - name: nlu-api
        image: your-registry/sanad-nlu-api:latest
        ports:
        - containerPort: 8010
        env:
        - name: API_KEY
          valueFrom:
            secretKeyRef:
              name: sanad-secrets
              key: api-key
        - name: DEVICE
          value: "cpu"
        - name: WORKERS
          value: "2"
        resources:
          requests:
            memory: "4Gi"
            cpu: "2"
          limits:
            memory: "8Gi"
            cpu: "4"
        volumeMounts:
        - name: models
          mountPath: /app/models
          readOnly: true
        livenessProbe:
          httpGet:
            path: /health
            port: 8010
          initialDelaySeconds: 60
          periodSeconds: 30
        readinessProbe:
          httpGet:
            path: /health
            port: 8010
          initialDelaySeconds: 30
          periodSeconds: 10
      volumes:
      - name: models
        persistentVolumeClaim:
          claimName: sanad-models-pvc
---
apiVersion: v1
kind: Service
metadata:
  name: sanad-nlu-api
spec:
  selector:
    app: sanad-nlu-api
  ports:
  - port: 8010
    targetPort: 8010
  type: ClusterIP
```

---

## Monitoring & Logging

### Health Check Endpoint
```bash
# Basic
curl http://localhost:8010/health

# With details
curl -H "X-API-Key: your-key" http://localhost:8010/health | jq .
```

### Key Metrics to Monitor
- `/health` status (healthy/degraded)
- Model loading time (startup)
- Request latency (p50, p95, p99)
- Error rate by endpoint
- Memory/CPU usage
- GPU memory (if using GPU)

### Logging
Structured JSON logs with fields:
- `timestamp`, `level`, `logger`, `message`
- Request ID via `X-Request-ID` header

---

## Security Checklist

- [ ] Set strong `API_KEY` in production
- [ ] Restrict `CORS_ORIGINS` to backend domain only
- [ ] Use HTTPS/TLS in production (reverse proxy)
- [ ] Run container as non-root user (Dockerfile does this)
- [ ] Mount models as read-only
- [ ] Set resource limits (memory/CPU)
- [ ] Enable rate limiting (NGINX or API gateway)
- [ ] Rotate API keys periodically
- [ ] Audit logs for suspicious activity
- [ ] Keep base images updated

---

## Troubleshooting

### Models Fail to Load
```bash
# Check model files exist
ls -la models/ARBERTv2_C_inv_freq/
ls -la models/kandil7_marbert/

# Check logs
docker logs sanad-nlu-api

# Common issues:
# - Missing model.safetensors
# - Permission denied on model files
# - Insufficient memory
```

### High Memory Usage
- Reduce `WORKERS` (each worker loads models separately)
- Use single worker with multiple threads
- Consider model quantization (int8)

### Slow Response Times
- Enable GPU (`DEVICE=cuda`)
- Increase `WORKERS` for CPU inference
- Check model loading (should only happen once)

### Health Check Fails
```bash
# Test inside container
docker exec sanad-nlu-api python -c "import requests; print(requests.get('http://localhost:8010/health').json())"

# Check if models loaded
docker exec sanad-nlu-api python -c "from api.model_loader import is_ready; print(is_ready())"
```

---

## Rollback Procedure

1. **Docker:** `docker compose up -d --force-recreate sanad-nlu-api` with previous image tag
2. **Kubernetes:** `kubectl rollout undo deployment/sanad-nlu-api`
3. **Direct:** Restart with previous code version

Model checkpoints are versioned separately - ensure compatible models are available.

---

## Support

For deployment issues, check:
1. Application logs
2. `/health` endpoint
3. Model file integrity
4. Resource constraints
5. Network connectivity (for model downloads)