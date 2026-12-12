"""
SANAD NLU - Conversation Manager with Slot Filling
====================================================
Manages multi-turn conversations, slot filling, and context.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Callable
from enum import Enum
import time
import uuid
from nlu_router import route
from response_templates import (
    SANADIntent, RESPONSE_TEMPLATES, format_response, get_followup_question,
    extract_slots, extract_slot_from_response, ALL_INTENTS
)


class ConversationState(str, Enum):
    """Conversation states."""
    IDLE = "IDLE"
    AWAITING_SLOT = "AWAITING_SLOT"
    CONFIRMING_ACTION = "CONFIRMING_ACTION"
    EMERGENCY_ACTIVE = "EMERGENCY_ACTIVE"


@dataclass
class SlotDefinition:
    """Definition of a slot for an intent."""
    name: str
    required: bool = True
    prompt: str = ""
    validator: Optional[Callable[[str], bool]] = None
    normalizer: Optional[Callable[[str], str]] = None


@dataclass
class IntentContext:
    """Context for an in-progress intent."""
    intent: SANADIntent
    slots: Dict[str, Any] = field(default_factory=dict)
    missing_slots: List[str] = field(default_factory=list)
    current_slot: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    confirmed: bool = False


@dataclass
class ConversationContext:
    """Full conversation context."""
    session_id: str
    state: ConversationState = ConversationState.IDLE
    intent_context: Optional[IntentContext] = None
    history: List[Dict[str, Any]] = field(default_factory=list)
    # User profile / preferences (loaded from backend)
    user_profile: Dict[str, Any] = field(default_factory=dict)
    # Emergency contacts, medications, etc. from backend
    user_data: Dict[str, Any] = field(default_factory=dict)
    last_activity: float = field(default_factory=time.time)


# ============================================================
# SLOT DEFINITIONS PER INTENT
# ============================================================

SLOT_DEFINITIONS: Dict[SANADIntent, List[SlotDefinition]] = {
    SANADIntent.CREATE_MEDICATION_REMINDER: [
        SlotDefinition("medication_name", True, "ما اسم الدواء؟"),
        SlotDefinition("time", True, "متى تريد التذكير؟ (مثال: الساعة 8 صباحاً)"),
        SlotDefinition("frequency_text", False, "كم مرة؟ (يومياً، أسبوعياً، أو اتركها فارغة)",
                       normalizer=lambda x: x or "يومياً"),
        SlotDefinition("dosage", False, "ما الجرعة؟ (اختياري)"),
    ],

    SANADIntent.MANAGE_MEDICATION: [
        SlotDefinition("action", True, "ماذا تريد؟ (إضافة، تعديل، حذف)"),
        SlotDefinition("medication_name", True, "ما اسم الدواء؟"),
        SlotDefinition("dosage", False, "الجرعة الجديدة؟ (اختياري)"),
        SlotDefinition("frequency", False, "التكرار الجديد؟ (اختياري)"),
    ],

    SANADIntent.GET_MEDICATION_SCHEDULE: [
        SlotDefinition("medication_name", False, "دواء معين؟ (اترك فارغاً للجميع)"),
    ],

    SANADIntent.CREATE_APPOINTMENT: [
        SlotDefinition("doctor_name", True, "مع من الموعد؟ (اسم الطبيب أو العيادة)"),
        SlotDefinition("date_time", True, "متى الموعد؟ (مثال: غداً الساعة 10)"),
        SlotDefinition("specialty", False, "التخصص؟ (اختياري)"),
        SlotDefinition("location_text", False, "أين؟ (اختياري)"),
        SlotDefinition("notes", False, "ملاحظات؟ (اختياري)"),
    ],

    SANADIntent.GET_APPOINTMENTS: [
        SlotDefinition("date_filter", False, "ليوم معين؟ (مثال: غداً، الأسبوع الجاي، أو اتركها فارغة)"),
    ],

    SANADIntent.CANCEL_APPOINTMENT: [
        SlotDefinition("doctor_name", True, "مع من الموعد الملغي؟"),
        SlotDefinition("date_time", True, "متى كان الموعد؟"),
    ],

    SANADIntent.CALL_CONTACT: [
        SlotDefinition("contact_name", True, "من تريد الاتصال به؟"),
    ],

    SANADIntent.SEND_MESSAGE: [
        SlotDefinition("contact_name", True, "لمن الرسالة؟"),
        SlotDefinition("message_preview", True, "ماذا تكتب في الرسالة؟"),
    ],

    SANADIntent.CONFIRM_SOS: [
        SlotDefinition("confirmation", True, "تؤكد الطوارئ؟ (نعم/لا)"),
    ],
}


# ============================================================
# CONVERSATION MANAGER CLASS
# ============================================================

class ConversationManager:
    """
    Manages multi-turn conversations with slot filling.

    Flow:
    1. User sends message -> NLU routes to intent
    2. If intent needs slots and they're missing -> ask for slots (AWAITING_SLOT)
    3. User provides slots -> fill them
    4. When all required slots filled -> confirm if needed -> execute
    5. Return response template filled with slots
    """

    def __init__(self, session_id: str = None, user_profile: Dict = None, user_data: Dict = None):
        self.context = ConversationContext(
            session_id=session_id or str(uuid.uuid4())[:8],
            user_profile=user_profile or {},
            user_data=user_data or {},
        )

    def process(self, user_text: str) -> Dict[str, Any]:
        """
        Process user input and return response.

        Returns:
            {
                "intent": str,
                "response": str,
                "state": str,
                "slots_filled": dict,
                "slots_missing": list,
                "requires_confirmation": bool,
                "source": str,
                "confidence": float,
            }
        """
        self.context.last_activity = time.time()

        # Add to history
        self.context.history.append({
            "role": "user",
            "text": user_text,
            "timestamp": self.context.last_activity,
        })

        # Handle based on current state
        if self.context.state == ConversationState.EMERGENCY_ACTIVE:
            return self._handle_emergency_active(user_text)

        if self.context.state == ConversationState.AWAITING_SLOT:
            return self._handle_awaiting_slot(user_text)

        if self.context.state == ConversationState.CONFIRMING_ACTION:
            return self._handle_confirming_action(user_text)

        # IDLE state - new intent from NLU
        return self._handle_new_intent(user_text)

    def _handle_new_intent(self, user_text: str) -> Dict[str, Any]:
        """Process a new intent from NLU."""
        # Get NLU prediction
        nlu_result = route(user_text)
        intent = SANADIntent(nlu_result["intent"])
        source = nlu_result["source"]
        confidence = nlu_result.get("conf")
        detail = nlu_result.get("detail")

        # Handle immediate intents (no slots needed)
        immediate_intents = {
            SANADIntent.SOS,
            SANADIntent.OUT_OF_SCOPE,
            SANADIntent.UNCLEAR,
        }

        if intent in immediate_intents:
            response = format_response(intent, {})
            self._add_bot_response(response)
            return {
                "intent": intent.value,
                "response": response,
                "state": self.context.state.value,
                "slots_filled": {},
                "slots_missing": [],
                "requires_confirmation": False,
                "source": source,
                "confidence": confidence,
                "detail": detail,
            }

        # Handle CONFIRM_SOS - needs explicit confirmation
        if intent == SANADIntent.CONFIRM_SOS:
            self.context.state = ConversationState.CONFIRMING_ACTION
            self.context.intent_context = IntentContext(intent=intent)
            response = format_response(intent, {})
            self._add_bot_response(response)
            return {
                "intent": intent.value,
                "response": response,
                "state": self.context.state.value,
                "slots_filled": {},
                "slots_missing": ["confirmation"],
                "requires_confirmation": True,
                "source": source,
                "confidence": confidence,
                "detail": detail,
            }

        # For other intents, check slot requirements
        slot_defs = SLOT_DEFINITIONS.get(intent, [])
        required_slots = [s.name for s in slot_defs if s.required]

        # Try to extract slots from user text (placeholder - integrates with backend)
        extracted = extract_slots(user_text, intent)

        # Also check user_data for pre-filled slots (medications, contacts, etc.)
        prefilled = self._prefill_from_user_data(intent)
        extracted.update(prefilled)

        # Check what's missing
        missing = [s for s in required_slots if s not in extracted or not extracted[s]]

        if not missing:
            # All slots filled - execute
            response = format_response(intent, extracted)
            self._add_bot_response(response)
            # Clear intent context
            self.context.intent_context = None
            return {
                "intent": intent.value,
                "response": response,
                "state": ConversationState.IDLE.value,
                "slots_filled": extracted,
                "slots_missing": [],
                "requires_confirmation": False,
                "source": source,
                "confidence": confidence,
                "detail": detail,
            }

        # Need to ask for slots
        self.context.state = ConversationState.AWAITING_SLOT
        self.context.intent_context = IntentContext(
            intent=intent,
            slots=extracted,
            missing_slots=missing,
            current_slot=missing[0],
        )

        # Ask for first missing slot
        slot_def = next(s for s in slot_defs if s.name == missing[0])
        response = slot_def.prompt or get_followup_question(intent) or "معلومات ناقصة، من فضلك أكمل."
        self._add_bot_response(response)

        return {
            "intent": intent.value,
            "response": response,
            "state": self.context.state.value,
            "slots_filled": extracted,
            "slots_missing": missing,
            "requires_confirmation": False,
            "source": source,
            "confidence": confidence,
            "detail": detail,
        }

    def _handle_awaiting_slot(self, user_text: str) -> Dict[str, Any]:
        """Handle user providing a slot value."""
        if not self.context.intent_context:
            self.context.state = ConversationState.IDLE
            return self._handle_new_intent(user_text)

        ctx = self.context.intent_context
        slot_name = ctx.current_slot
        slot_defs = SLOT_DEFINITIONS.get(ctx.intent, [])
        slot_def = next((s for s in slot_defs if s.name == slot_name), None)

        # Extract slot value from response using smart extraction
        value = extract_slot_from_response(user_text, slot_name, ctx.intent)

        # Normalize/validate
        if slot_def and slot_def.normalizer:
            value = slot_def.normalizer(value)
        if slot_def and slot_def.validator and not slot_def.validator(value):
            # Invalid - ask again
            response = f"القيمة غير صحيحة. {slot_def.prompt}"
            self._add_bot_response(response)
            return {
                "intent": ctx.intent.value,
                "response": response,
                "state": self.context.state.value,
                "slots_filled": ctx.slots,
                "slots_missing": ctx.missing_slots,
                "requires_confirmation": False,
            }

        # Store slot
        ctx.slots[slot_name] = value
        ctx.missing_slots.remove(slot_name)

        # Check if more slots needed
        if ctx.missing_slots:
            ctx.current_slot = ctx.missing_slots[0]
            next_slot_def = next((s for s in slot_defs if s.name == ctx.current_slot), None)
            response = next_slot_def.prompt if next_slot_def else "معلومات إضافية؟"
            self._add_bot_response(response)
            return {
                "intent": ctx.intent.value,
                "response": response,
                "state": self.context.state.value,
                "slots_filled": ctx.slots,
                "slots_missing": ctx.missing_slots,
                "requires_confirmation": False,
            }

        # All slots filled - check if confirmation needed
        if ctx.intent in {SANADIntent.CREATE_APPOINTMENT, SANADIntent.CANCEL_APPOINTMENT,
                          SANADIntent.MANAGE_MEDICATION}:
            self.context.state = ConversationState.CONFIRMING_ACTION
            response = f"تأكيد: {format_response(ctx.intent, ctx.slots)}. هل تؤكد؟ (نعم/لا)"
            self._add_bot_response(response)
            return {
                "intent": ctx.intent.value,
                "response": response,
                "state": self.context.state.value,
                "slots_filled": ctx.slots,
                "slots_missing": [],
                "requires_confirmation": True,
            }

        # Execute immediately
        response = format_response(ctx.intent, ctx.slots)
        self._add_bot_response(response)
        self.context.state = ConversationState.IDLE
        self.context.intent_context = None
        return {
            "intent": ctx.intent.value,
            "response": response,
            "state": ConversationState.IDLE.value,
            "slots_filled": ctx.slots,
            "slots_missing": [],
            "requires_confirmation": False,
        }

    def _handle_confirming_action(self, user_text: str) -> Dict[str, Any]:
        """Handle user confirmation."""
        if not self.context.intent_context:
            self.context.state = ConversationState.IDLE
            return self._handle_new_intent(user_text)

        ctx = self.context.intent_context
        text = user_text.strip().lower()

        # Check for affirmative
        affirmative = {"نعم", "أيوة", "ايوه", "طبعاً", "أكيد", "موافق", "yes", "y", "ok"}
        negative = {"لا", "لاا", "لأ", "مش", "مو", "ما", "لا أريد", "إلغاء", "الغاء", "no", "n", "cancel"}

        if any(word in text for word in affirmative):
            ctx.confirmed = True
            response = format_response(ctx.intent, ctx.slots)
            self._add_bot_response(response)
            self.context.state = ConversationState.IDLE
            self.context.intent_context = None
            return {
                "intent": ctx.intent.value,
                "response": response,
                "state": ConversationState.IDLE.value,
                "slots_filled": ctx.slots,
                "slots_missing": [],
                "requires_confirmation": False,
            }

        if any(word in text for word in negative):
            response = "تم الإلغاء. كيف يمكنني مساعدتك غير ذلك؟"
            self._add_bot_response(response)
            self.context.state = ConversationState.IDLE
            self.context.intent_context = None
            return {
                "intent": "CANCELLED",
                "response": response,
                "state": ConversationState.IDLE.value,
                "slots_filled": {},
                "slots_missing": [],
                "requires_confirmation": False,
            }

        # Unclear - ask again
        response = "لم أفهم. قل \"نعم\" للتأكيد أو \"لا\" للإلغاء."
        self._add_bot_response(response)
        return {
            "intent": ctx.intent.value,
            "response": response,
            "state": self.context.state.value,
            "slots_filled": ctx.slots,
            "slots_missing": [],
            "requires_confirmation": True,
        }

    def _handle_emergency_active(self, user_text: str) -> Dict[str, Any]:
        """Handle emergency active state."""
        # In real implementation, this would interface with emergency services
        response = "طوارئ نشطة. يرجى البقاء على الخط."
        self._add_bot_response(response)
        return {
            "intent": "SOS_ACTIVE",
            "response": response,
            "state": ConversationState.EMERGENCY_ACTIVE.value,
            "slots_filled": {},
            "slots_missing": [],
            "requires_confirmation": False,
        }

    def _prefill_from_user_data(self, intent: SANADIntent) -> Dict[str, Any]:
        """Pre-fill slots from user_data (medications, contacts, appointments)."""
        prefilled = {}
        ud = self.context.user_data

        if intent in {SANADIntent.CREATE_MEDICATION_REMINDER, SANADIntent.MANAGE_MEDICATION,
                      SANADIntent.GET_MEDICATION_SCHEDULE}:
            # Could pre-fill from known medications
            if "medications" in ud and ud["medications"]:
                # For now, don't auto-fill - let user specify
                pass

        if intent in {SANADIntent.CALL_CONTACT, SANADIntent.SEND_MESSAGE}:
            if "contacts" in ud and ud["contacts"]:
                pass

        if intent in {SANADIntent.CREATE_APPOINTMENT, SANADIntent.GET_APPOINTMENTS,
                      SANADIntent.CANCEL_APPOINTMENT}:
            if "doctors" in ud and ud["doctors"]:
                pass

        return prefilled

    def _add_bot_response(self, response: str):
        """Add bot response to history."""
        self.context.history.append({
            "role": "assistant",
            "text": response,
            "timestamp": time.time(),
        })

    def get_history(self) -> List[Dict[str, Any]]:
        """Get conversation history."""
        return self.context.history

    def reset(self):
        """Reset conversation."""
        self.context.state = ConversationState.IDLE
        self.context.intent_context = None
        self.context.history = []

    def get_session_info(self) -> Dict[str, Any]:
        """Get session info."""
        return {
            "session_id": self.context.session_id,
            "state": self.context.state.value,
            "intent": self.context.intent_context.intent.value if self.context.intent_context else None,
            "slots_filled": self.context.intent_context.slots if self.context.intent_context else {},
            "slots_missing": self.context.intent_context.missing_slots if self.context.intent_context else [],
            "turns": len(self.context.history) // 2,
        }


# ============================================================
# FACTORY FUNCTION
# ============================================================

def create_conversation_manager(session_id: str = None,
                                 user_profile: Dict = None,
                                 user_data: Dict = None) -> ConversationManager:
    """Create a new conversation manager."""
    return ConversationManager(session_id, user_profile, user_data)


if __name__ == "__main__":
    # Quick test
    print("=== Conversation Manager Test ===\n")

    mgr = create_conversation_manager(user_data={
        "medications": [{"name": "دواء الضغط", "time": "8:00"}],
        "contacts": [{"name": "ابني أحمد", "phone": "01012345678"}],
        "doctors": [{"name": "د. أحمد علي", "specialty": "قلب"}],
    })

    # Test multi-turn: Create medication reminder
    test_inputs = [
        "فكرني بالدواء",
        "دواء الضغط",
        "الساعة 8 صباحاً",
        "يومياً",
    ]

    for i, text in enumerate(test_inputs):
        print(f"\n--- Turn {i+1}: User: {text} ---")
        result = mgr.process(text)
        print(f"Intent: {result['intent']}")
        print(f"State: {result['state']}")
        print(f"Response: {result['response']}")
        print(f"Slots filled: {result['slots_filled']}")
        print(f"Slots missing: {result['slots_missing']}")

    print("\n=== History ===")
    for h in mgr.get_history():
        print(f"  {h['role']}: {h['text'][:80]}")