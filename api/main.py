"""
SANAD NLU API - Main FastAPI Application
"""
import time
import logging
import os
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, Request, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import ValidationError

from api.config import get_settings
from api.schemas import (
    UnderstandRequest,
    UnderstandResponse,
    RenderRequest,
    RenderResponse,
    HealthResponse,
    IntentsResponse,
    IntentInfo,
    ErrorResponse,
)
from api.services import (
    run_nlu_understanding,
    render_response,
    get_intent_info,
)
from api.model_loader import load_all_models, is_ready, get_model_info

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='{"timestamp": "%(asctime)s", "level": "%(levelname)s", "logger": "%(name)s", "message": "%(message)s"}'
)
logger = logging.getLogger(__name__)

# Track startup time
_start_time = time.time()

# Import nlu_router to set prediction functions
import sys
import os
scripts_dir = os.path.join(os.path.dirname(__file__), '..', 'scripts')
sys.path.insert(0, scripts_dir)
from nlu_router import set_predict_functions
from api.model_loader import predict as model_predict

# API Key security (optional)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Depends(api_key_header)) -> Optional[str]:
    """Verify API key if configured."""
    settings = get_settings()
    if settings.api_key and api_key != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key"
        )
    return api_key


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler - load models on startup."""
    global _start_time
    _start_time = time.time()

    logger.info("Starting SANAD NLU API...")

    # Load models
    try:
        load_all_models()
        logger.info("Models loaded successfully")

        # Connect nlu_router to API's model loader
        set_predict_functions(
            lambda text, max_len: model_predict("kandil7", text, max_len),
            lambda text, max_len: model_predict("arbertv2", text, max_len),
        )
        logger.info("NLU router connected to model loader")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        # Don't raise - let health check report the failure

    yield

    logger.info("Shutting down SANAD NLU API...")


# Create FastAPI app
settings = get_settings()

app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description=settings.api_description,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")] if settings.cors_origins != "*" else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request ID middleware
@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(time.time_ns())[:8])
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            error_code=f"HTTP_{exc.status_code}",
            request_id=getattr(request.state, "request_id", None)
        ).model_dump()
    )


@app.exception_handler(ValidationError)
async def validation_exception_handler(request: Request, exc: ValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=ErrorResponse(
            error="Request validation failed",
            error_code="VALIDATION_ERROR",
            request_id=getattr(request.state, "request_id", None)
        ).model_dump()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="Internal server error",
            error_code="INTERNAL_ERROR",
            request_id=getattr(request.state, "request_id", None)
        ).model_dump()
    )


# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Health check endpoint.
    Returns API status, model loading status, and system info.
    """
    model_info = get_model_info()
    models_ready = is_ready()

    return HealthResponse(
        status="healthy" if models_ready else "degraded",
        api_version=settings.api_version,
        models=model_info.get("models", {}),
        device=settings.device,
        uptime_seconds=time.time() - _start_time
    )


@app.post(
    "/api/v1/nlu/understand",
    response_model=UnderstandResponse,
    tags=["NLU"],
    dependencies=[Depends(verify_api_key)]
)
async def understand(request: UnderstandRequest):
    """
    NLU Understanding Endpoint.

    Receives Arabic user text and returns structured NLU result including:
    - Intent classification
    - Extracted slots/entities
    - Missing required information
    - Processing status for backend

    The Backend should use the `status` field to determine next action:
    - `ready_for_backend`: All required info present, call backend operation
    - `needs_information`: Ask user followup_question
    - `unclear`: Ask user to rephrase
    - `out_of_scope`: Inform user of supported capabilities
    - `confirmation_required`: Confirm emergency action (SOS)
    """
    if not is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded yet"
        )

    try:
        result = run_nlu_understanding(request.text)

        return UnderstandResponse(
            request_id=result.request_id,
            intent=result.intent,
            source=result.source,
            confidence=result.confidence,
            detail=result.detail,
            slots=result.slots,
            missing_slots=result.missing_slots,
            status=result.status,
            followup_question=result.followup_question
        )

    except Exception as e:
        logger.error(f"NLU understanding failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="NLU processing failed"
        )


@app.post(
    "/api/v1/responses/render",
    response_model=RenderResponse,
    tags=["NLU"],
    dependencies=[Depends(verify_api_key)]
)
async def render(request: RenderRequest):
    """
    Response Rendering Endpoint.

    Receives:
    - Intent (from NLU understanding)
    - Slots (from NLU + any backend-resolved entities)
    - Backend Result (actual operation outcome from Backend)

    Returns final Arabic response using deterministic templates.
    """
    if not is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded yet"
        )

    try:
        # Convert BackendResult to dict for template system
        backend_result = request.backend_result.model_dump(exclude_none=True)

        result = render_response(
            intent=request.intent,
            slots=request.slots,
            backend_result=backend_result
        )

        return RenderResponse(**result)

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Response rendering failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Response rendering failed"
        )


@app.get(
    "/api/v1/intents",
    response_model=IntentsResponse,
    tags=["NLU"],
    dependencies=[Depends(verify_api_key)]
)
async def list_intents():
    """Get list of all supported SANAD intents with their schemas."""
    intents = get_intent_info()
    return IntentsResponse(intents=[IntentInfo(**i) for i in intents])


# ============================================================
# ROOT
# ============================================================

@app.get("/", include_in_schema=False)
async def root():
    """API root - redirect to docs."""
    return {
        "name": settings.api_title,
        "version": settings.api_version,
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "understand": "/api/v1/nlu/understand",
            "render": "/api/v1/responses/render",
            "intents": "/api/v1/intents"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
        workers=settings.workers,
        log_level=settings.log_level.lower(),
    )