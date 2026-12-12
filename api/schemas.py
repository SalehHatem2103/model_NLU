"""
SANAD NLU API - Pydantic Schemas
Request/Response models for API endpoints.
"""
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from enum import Enum


class NLUStatus(str, Enum):
    """NLU processing status."""
    READY_FOR_BACKEND = "ready_for_backend"
    NEEDS_INFORMATION = "needs_information"
    UNCLEAR = "unclear"
    OUT_OF_SCOPE = "out_of_scope"
    CONFIRMATION_REQUIRED = "confirmation_required"


class BackendResultStatus(str, Enum):
    """Backend operation result status."""
    SUCCESS = "success"
    FAILED = "failed"
    NOT_FOUND = "not_found"
    UNAVAILABLE = "unavailable"
    EMPTY = "empty"
    MISSING_INFORMATION = "missing_information"


class UnderstandRequest(BaseModel):
    """Request for NLU understanding endpoint."""
    text: str = Field(..., min_length=1, max_length=1000, description="Arabic user input text")
    context: Optional[Dict[str, Any]] = Field(default=None, description="Optional conversation context")


class SlotInfo(BaseModel):
    """Information about a slot."""
    name: str
    value: Any
    required: bool = False


class UnderstandResponse(BaseModel):
    """Response from NLU understanding endpoint."""
    request_id: str = Field(..., description="Unique request identifier")
    intent: str = Field(..., description="Classified SANAD intent")
    source: str = Field(..., description="Classification source (rule, massive, kandil7, gate, veto)")
    confidence: Optional[float] = Field(default=None, description="Model confidence score (0-1)")
    detail: str = Field(default="", description="Internal classification detail")
    slots: Dict[str, Any] = Field(default_factory=dict, description="Extracted slots/entities")
    missing_slots: List[str] = Field(default_factory=list, description="Required slots not found in input")
    status: NLUStatus = Field(..., description="Processing status for backend")
    followup_question: Optional[str] = Field(default=None, description="Arabic follow-up question if slots missing")


class BackendResult(BaseModel):
    """Backend operation result for response rendering."""
    status: BackendResultStatus = Field(..., description="Operation result status")
    data: Optional[Any] = Field(default=None, description="Backend response data (dict, list, or any)")
    error_code: Optional[str] = Field(default=None, description="Error code if failed")
    error_message: Optional[str] = Field(default=None, description="Error message if failed")
    medication_name: Optional[str] = Field(default=None, description="Medication name for not_found")
    doctor_name: Optional[str] = Field(default=None, description="Doctor name for not_found")
    date_time: Optional[str] = Field(default=None, description="Date/time for not_found")
    contact_name: Optional[str] = Field(default=None, description="Contact name for not_found")
    alternative_time: Optional[str] = Field(default=None, description="Alternative time if proposed")
    alternative_doctor: Optional[str] = Field(default=None, description="Alternative doctor if proposed")


class RenderRequest(BaseModel):
    """Request for response rendering endpoint."""
    intent: str = Field(..., description="SANAD intent identifier")
    slots: Dict[str, Any] = Field(default_factory=dict, description="Filled slots from NLU + backend")
    backend_result: BackendResult = Field(..., description="Actual backend operation result")


class RenderResponse(BaseModel):
    """Response from response rendering endpoint."""
    intent: str = Field(..., description="SANAD intent identifier")
    response: str = Field(..., description="Final Arabic response text")
    status: str = Field(..., description="Response status (success, failed, not_found, etc.)")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Overall API status")
    api_version: str = Field(..., description="API version")
    models: Dict[str, Any] = Field(default_factory=dict, description="Model loading status")
    device: str = Field(..., description="Inference device (cpu/cuda)")
    uptime_seconds: Optional[float] = Field(default=None, description="Server uptime")


class IntentInfo(BaseModel):
    """Information about a supported intent."""
    intent: str
    category: str
    has_template: bool
    required_slots: List[str] = []
    optional_slots: List[str] = []
    has_followup: bool = False
    followup_question: Optional[str] = None
    template_preview: Optional[str] = None


class IntentsResponse(BaseModel):
    """List of all supported intents."""
    intents: List[IntentInfo]


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    error_code: Optional[str] = None
    request_id: Optional[str] = None