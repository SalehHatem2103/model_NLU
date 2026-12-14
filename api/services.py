"""
SANAD NLU API - Core Services
Wraps the existing NLU components for API use.
"""
import sys
import os
import uuid
import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass

# Add scripts directory to path
scripts_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'scripts')
sys.path.insert(0, scripts_dir)

from nlu_router import route
from response_templates import (
    SANADIntent,
    format_response,
    extract_slots,
    get_followup_question,
    RESPONSE_TEMPLATES,
    ResponseTemplate,
)
from route_command import normalize, candidates
from api.model_loader import predict as model_predict

logger = logging.getLogger(__name__)


@dataclass
class NLUResult:
    """Structured NLU result for API response."""
    request_id: str
    intent: str
    source: str
    confidence: Optional[float]
    detail: str
    slots: Dict[str, Any]
    missing_slots: List[str]
    status: str  # ready_for_backend, needs_information, unclear, out_of_scope, confirmation_required
    followup_question: Optional[str] = None


# Intent categories for status determination
INTENT_CATEGORIES = {
    "medication": {
        "GET_MEDICATIONS",
        "GET_MEDICATION_SCHEDULE",
        "CREATE_MEDICATION_REMINDER",
        "UPDATE_MEDICATION_STATUS",
        "MANAGE_MEDICATION",
    },
    "appointment": {
        "GET_APPOINTMENTS",
        "CREATE_APPOINTMENT",
        "CANCEL_APPOINTMENT",
    },
    "communication": {
        "CALL_CONTACT",
        "SEND_MESSAGE",
    },
    "emergency": {
        "SOS",
        "CONFIRM_SOS",
    },
    "system": {
        "UNCLEAR",
        "OUT_OF_SCOPE",
    },
}


# Required slots per intent (from response templates)
INTENT_REQUIRED_SLOTS = {
    intent.value: list(template.required_slots)
    for intent, template in RESPONSE_TEMPLATES.items()
}


def categorize_intent(intent: str) -> str:
    """Get category for an intent."""
    for category, intents in INTENT_CATEGORIES.items():
        if intent in intents:
            return category
    return "unknown"


def determine_status(intent: str, slots: Dict[str, Any], source: str) -> Tuple[str, Optional[str]]:
    """
    Determine the NLU processing status and followup question.

    Returns:
        Tuple of (status, followup_question)
    """
    category = categorize_intent(intent)

    # System intents have special handling
    if intent == "UNCLEAR":
        return "unclear", get_followup_question(SANADIntent.UNCLEAR)
    if intent == "OUT_OF_SCOPE":
        return "out_of_scope", get_followup_question(SANADIntent.OUT_OF_SCOPE)
    if intent == "SOS":
        return "ready_for_backend", None
    if intent == "CONFIRM_SOS":
        return "confirmation_required", get_followup_question(SANADIntent.CONFIRM_SOS)

    # Check for missing required slots
    required = INTENT_REQUIRED_SLOTS.get(intent, [])
    missing = [s for s in required if s not in slots or not slots[s]]

    if missing:
        template = RESPONSE_TEMPLATES.get(SANADIntent(intent))
        followup = template.followup if template else None
        return "needs_information", followup

    return "ready_for_backend", None


def run_nlu_understanding(text: str) -> NLUResult:
    """
    Run the complete NLU pipeline on input text.

    Args:
        text: Arabic user input text

    Returns:
        NLUResult with intent, slots, and status
    """
    request_id = str(uuid.uuid4())[:8]

    # DEBUG: Log the received text
    logger.info(f"NLU Input: text={text!r}, bytes={text.encode('utf-8')!r}")

    # Run the existing NLU router
    result = route(text)
    intent = result.get("intent", "OUT_OF_SCOPE")
    source = result.get("source", "none")
    confidence = result.get("conf")
    detail = result.get("detail", "")

    logger.info(f"NLU Result: intent={intent}, source={source}, detail={detail}")

    # Extract slots using existing slot extraction
    try:
        intent_enum = SANADIntent(intent)
        slots = extract_slots(text, intent_enum)
    except ValueError:
        # Unknown intent, no slot extraction
        slots = {}
        intent_enum = None

    # Determine status and followup
    status, followup = determine_status(intent, slots, source)

    return NLUResult(
        request_id=request_id,
        intent=intent,
        source=source,
        confidence=confidence,
        detail=detail,
        slots=slots,
        missing_slots=[s for s in INTENT_REQUIRED_SLOTS.get(intent, []) if s not in slots or not slots[s]],
        status=status,
        followup_question=followup,
    )


def render_response(
    intent: str,
    slots: Dict[str, Any],
    backend_result: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Render final Arabic response using response templates.

    Args:
        intent: SANAD intent identifier
        slots: Extracted/filled slots
        backend_result: Actual backend operation result

    Returns:
        Dict with response text and status
    """
    try:
        intent_enum = SANADIntent(intent)
    except ValueError:
        return {
            "intent": intent,
            "response": "عذراً، نية غير معروفة.",
            "status": "error"
        }

    # Format response using existing template system
    response_text = format_response(intent_enum, slots, backend_result)

    # Determine response status from backend result
    backend_status = backend_result.get("status", "success")
    if backend_status == "success":
        response_status = "success"
    elif backend_status == "failed":
        response_status = "failed"
    elif backend_status == "not_found":
        response_status = "not_found"
    elif backend_status == "unavailable":
        response_status = "unavailable"
    elif backend_status == "empty":
        response_status = "empty"
    elif backend_status == "missing_information":
        response_status = "needs_information"
    else:
        response_status = "success"

    return {
        "intent": intent,
        "response": response_text,
        "status": response_status
    }


def get_intent_info() -> List[Dict[str, Any]]:
    """Get information about all supported intents."""
    result = []
    for intent in SANADIntent:
        template = RESPONSE_TEMPLATES.get(intent)
        if template:
            result.append({
                "intent": intent.value,
                "category": categorize_intent(intent.value),
                "has_template": True,
                "required_slots": list(template.required_slots),
                "optional_slots": list(template.optional_slots),
                "has_followup": template.followup is not None,
                "followup_question": template.followup,
                "template_preview": template.template[:100] + "..." if len(template.template) > 100 else template.template
            })
        else:
            result.append({
                "intent": intent.value,
                "category": categorize_intent(intent.value),
                "has_template": False
            })
    return result