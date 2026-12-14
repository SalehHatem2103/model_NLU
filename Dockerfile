# SANAD NLU API - Dockerfile
# Multi-stage build for smaller production image

# ============================================================
# Build Stage
# ============================================================
FROM python:3.11-slim AS builder

# Install system dependencies for building
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements-api.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --user -r requirements-api.txt

# ============================================================
# Runtime Stage
# ============================================================
FROM python:3.11-slim AS runtime

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -r sanad && useradd -r -g sanad sanad

# Set working directory
WORKDIR /app

# Copy Python packages from builder
COPY --from=builder /root/.local /home/sanad/.local

# Copy application code
COPY --chown=sanad:sanad api/ ./api/
COPY --chown=sanad:sanad scripts/ ./scripts/
COPY --chown=sanad:sanad models/ ./models/

# Copy configuration files
COPY --chown=sanad:sanad .env.example .env.example

# Set Python path
ENV PATH="/home/sanad/.local/bin:${PATH}"
ENV PYTHONPATH="/app:${PYTHONPATH}"

# Hugging Face settings (disable async loading, use local files)
ENV HF_DEACTIVATE_ASYNC_LOAD=1
ENV DISABLE_SAFETENSORS_CONVERSION=1
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HUB_OFFLINE=1

# Switch to non-root user
USER sanad

# Expose port
EXPOSE 8010

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8010/health', timeout=5)" || exit 1

# Run application
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8010"]