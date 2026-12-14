"""
SANAD NLU - Deterministic Arabic Response Templates
====================================================
TTS-ready Arabic responses for all SANAD intents.
No randomness, no LLM - fixed templates with slot placeholders.
"""

from typing import Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum


class SANADIntent(str, Enum):
    """All SANAD intent types."""
    # Medication
    GET_MEDICATIONS = "GET_MEDICATIONS"
    GET_MEDICATION_SCHEDULE = "GET_MEDICATION_SCHEDULE"
    CREATE_MEDICATION_REMINDER = "CREATE_MEDICATION_REMINDER"
    UPDATE_MEDICATION_STATUS = "UPDATE_MEDICATION_STATUS"
    MANAGE_MEDICATION = "MANAGE_MEDICATION"  # Legacy intent (not produced by current rules)

    # Appointments
    GET_APPOINTMENTS = "GET_APPOINTMENTS"
    CREATE_APPOINTMENT = "CREATE_APPOINTMENT"
    CANCEL_APPOINTMENT = "CANCEL_APPOINTMENT"

    # Communication
    CALL_CONTACT = "CALL_CONTACT"
    SEND_MESSAGE = "SEND_MESSAGE"

    # Emergency
    SOS = "SOS"
    CONFIRM_SOS = "CONFIRM_SOS"

    # System
    UNCLEAR = "UNCLEAR"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


@dataclass
class ResponseTemplate:
    """A response template with optional slot placeholders."""
    intent: SANADIntent
    # Template with {slot} placeholders
    template: str
    # Required slots for this template
    required_slots: tuple = ()
    # Optional slots
    optional_slots: tuple = ()
    # Follow-up question if slots missing
    followup: Optional[str] = None


# ============================================================
# RESPONSE TEMPLATES - organizada por intent
# ============================================================

RESPONSE_TEMPLATES: Dict[SANADIntent, ResponseTemplate] = {
    # ---- Medication ----
    SANADIntent.GET_MEDICATIONS: ResponseTemplate(
        intent=SANADIntent.GET_MEDICATIONS,
        template="دي قائمة أدويتك المسجلة عندنا: {medication_list}",
        required_slots=(),  # Backend provides medication_list, not user
        optional_slots=("medication_list",),
        followup="عايز تشوف قائمة أدويتك؟"
    ),

    SANADIntent.GET_MEDICATION_SCHEDULE: ResponseTemplate(
        intent=SANADIntent.GET_MEDICATION_SCHEDULE,
        template="دي مواعيد أدويتك: {medication_list}. {next_dose_info}",
        required_slots=(),  # Backend provides medication_list, not user
        optional_slots=("medication_list", "next_dose_info"),
        followup="هل تريد معرفة مواعيد دواء معين؟"
    ),

    SANADIntent.CREATE_MEDICATION_REMINDER: ResponseTemplate(
        intent=SANADIntent.CREATE_MEDICATION_REMINDER,
        template="تم إنشاء تذكير دواء {medication_name} في {time}. {frequency_text}",
        required_slots=("medication_name", "time"),
        optional_slots=("frequency_text", "dosage"),
        followup="ما اسم الدواء وموعد التذكير؟"
    ),

    SANADIntent.UPDATE_MEDICATION_STATUS: ResponseTemplate(
        intent=SANADIntent.UPDATE_MEDICATION_STATUS,
        template="{status_text} {medication_name}. {details}",
        required_slots=("medication_name", "dose_status"),
        optional_slots=("details", "dosage", "time_ref"),
        followup="تقصد أنهي دواء؟"
    ),

    # Legacy intent kept for backward compatibility (not produced by current rules)
    SANADIntent.MANAGE_MEDICATION: ResponseTemplate(
        intent=SANADIntent.MANAGE_MEDICATION,
        template="تم {action} دواء {medication_name}. {details}",
        required_slots=("action", "medication_name"),
        optional_slots=("details", "dosage", "frequency"),
        followup="ما اسم الدواء وما الإجراء المطلوب؟"
    ),

    # ---- Appointments ----
    SANADIntent.GET_APPOINTMENTS: ResponseTemplate(
        intent=SANADIntent.GET_APPOINTMENTS,
        template="مواعيدك القادمة: {appointments_list}. {no_appointments_text}",
        required_slots=(),
        optional_slots=("appointments_list", "no_appointments_text", "date_filter"),
        followup="هل تريد مواعيد يوم معين؟"
    ),

    SANADIntent.CREATE_APPOINTMENT: ResponseTemplate(
        intent=SANADIntent.CREATE_APPOINTMENT,
        template="تم حجز موعد مع {doctor_name} في {date_time}. {location_text}",
        required_slots=("doctor_name", "date_time"),
        optional_slots=("location_text", "specialty", "notes"),
        followup="مع من الموعد ومتى؟"
    ),

    SANADIntent.CANCEL_APPOINTMENT: ResponseTemplate(
        intent=SANADIntent.CANCEL_APPOINTMENT,
        template="تم إلغاء موعدك مع {doctor_name} في {date_time}. {confirmation}",
        required_slots=("doctor_name", "date_time"),
        optional_slots=("confirmation",),
        followup="أي موعد تريد إلغاءه؟"
    ),

    # ---- Communication ----
    SANADIntent.CALL_CONTACT: ResponseTemplate(
        intent=SANADIntent.CALL_CONTACT,
        template="جاري الاتصال بـ {contact_name}...",
        required_slots=("contact_name",),
        optional_slots=("phone_number", "relationship"),
        followup="من تريد الاتصال به؟"
    ),

    SANADIntent.SEND_MESSAGE: ResponseTemplate(
        intent=SANADIntent.SEND_MESSAGE,
        template="تم إرسال رسالتك إلى {contact_name}: \"{message_preview}\"",
        required_slots=("contact_name", "message_preview"),
        optional_slots=("full_message",),
        followup="لمن تريد إرسال الرسالة وماذا تكتب؟"
    ),

    # ---- Emergency ----
    SANADIntent.SOS: ResponseTemplate(
        intent=SANADIntent.SOS,
        template=" تم تفعيل وضع الطوارئ. جاري الاتصال بالطوارئ ({emergency_number}) وإرسال موقعك لجهات الاتصال المحددة.",
        required_slots=(),
        optional_slots=("emergency_number", "location", "emergency_contacts"),
        followup=None  # No followup for SOS
    ),

    SANADIntent.CONFIRM_SOS: ResponseTemplate(
        intent=SANADIntent.CONFIRM_SOS,
        template="يبدو أنك في موقف طارئ. هل تريدني أن أتصل بالطوارئ ({emergency_number}) أو بأحد جهات الاتصال المحددة؟ قل \"نعم\" للتأكيد أو \"لا\" للإلغاء.",
        required_slots=(),
        optional_slots=("emergency_number", "emergency_contacts"),
        followup="هل تؤكد طلب الطوارئ؟"
    ),

    # ---- System ----
    SANADIntent.UNCLEAR: ResponseTemplate(
        intent=SANADIntent.UNCLEAR,
        template="لم أفهم طلبك بوضوح. يمكنك تجربة: \"فكرني بالدواء الساعة 3\"، \"احجز لي عند دكتور أحمد بكره\"، \"اتصل بابني\"، أو \"الحقني\" للطوارئ.",
        required_slots=(),
        optional_slots=(),
        followup=None
    ),

    SANADIntent.OUT_OF_SCOPE: ResponseTemplate(
        intent=SANADIntent.OUT_OF_SCOPE,
        template="هذا الطلب خارج نطاق مساعدتي. يمكنني مساعدتك في: مواعيد الأدوية، مواعيد الأطباء، المكالمات، الرسائل، والطوارئ.",
        required_slots=(),
        optional_slots=(),
        followup=None
    ),
}


# ============================================================
# SLOT EXTRACTION HELPERS (placeholder - integrates with backend)
# ============================================================

import re

def extract_slots(text: str, intent: SANADIntent) -> Dict[str, Any]:
    """
    Extract slots from user text for a given intent.
    Uses simple heuristics - real implementation needs backend/entity resolution.
    """
    text = text.strip()
    slots = {}

    if intent == SANADIntent.GET_MEDICATIONS:
        # No specific slots to extract from user text for listing medications
        # Backend will provide the medication list
        pass

    elif intent == SANADIntent.GET_MEDICATION_SCHEDULE:
        # Extract medication name if specified (e.g., "مواعيد دواء الضغط", "إمتى ميعاد دواء السكر")
        # Look for دواء/دوا followed by medication name (multiple words)
        # Capture until time keyword, schedule keyword, or end of string
        med_match = re.search(r'(?:دوا|دواء)\s+(.+)', text)
        if med_match:
            med_name = med_match.group(1).strip()
            # Remove trailing time/schedule words
            med_name = re.sub(r'\s+(?:الساعة|في|إمتى|امتى|متى|بكرة|غداً|كل|يوم|أسبوع|الصبح|المساء|مواعيد|جدول|وقت|ميعاد).*$', '', med_name)
            time_words = {'الساعة', 'في', 'كل', 'يوم', 'أسبوع', 'شهر', 'ساعة', 'دقيقة', 'صباح', 'مساء', 'الصبح', 'المساء', 'إمتى', 'امتى', 'متى', 'مواعيد', 'جدول', 'وقت', 'ميعاد'}
            if med_name not in time_words and not re.match(r'^\d', med_name) and med_name:
                slots['medication_name'] = med_name
        # Extract time/date filter if specified
        time_match = re.search(r'(?:الساعة|في|غداً|بكرة|بعد\s+\w+)\s*([\d:]+(?:\s*(?:صباحاً|مساء|م))?)', text)
        if time_match:
            slots['time_filter'] = time_match.group(1)
        elif 'غداً' in text or 'بكرة' in text:
            slots['time_filter'] = 'غداً'
        elif 'الأسبوع' in text:
            slots['time_filter'] = 'هذا الأسبوع'

    elif intent == SANADIntent.CREATE_MEDICATION_REMINDER:
        # Extract medication name - look for medicine names after "دوا/دواء"
        med_match = re.search(r'(?:دوا|دواء)\s+(.+)', text)
        if med_match:
            med_name = med_match.group(1).strip()
            # Remove leading time words (e.g., "الساعة 8" -> "")
            med_name = re.sub(r'^(?:الساعة|في|كل|يوم|أسبوع|شهر|صباح|مساء|الصبح|المساء|بكرة|غداً)\s+', '', med_name)
            # Remove trailing time/reminder words
            med_name = re.sub(r'\s+(?:الساعة|في|كل|يوم|أسبوع|صباح|مساء|بكرة|غداً|فكرني|نبهني|ذكرني|اضبط|حط|عمل|اعمل).*$', '', med_name)
            # Filter out time words and common false positives
            time_words = {'الساعة', 'في', 'كل', 'يوم', 'أسبوع', 'شهر', 'ساعة', 'دقيقة', 'صباح', 'مساء', 'الصبح', 'المساء', 'بكرة', 'غداً'}
            if med_name not in time_words and not re.match(r'^\d', med_name) and med_name:
                slots['medication_name'] = med_name
        # Extract time
        time_match = re.search(r'(?:الساعة|في)\s+([\d:]+(?:\s*(?:صباحاً|مساء|م))?)', text)
        if time_match:
            slots['time'] = time_match.group(1)
        # Also check for relative time expressions
        elif 'بكرة' in text or 'غداً' in text:
            slots['time'] = 'بكرة' if 'بكرة' in text else 'غداً'
        # Extract frequency
        if 'يومي' in text or 'كل يوم' in text:
            slots['frequency_text'] = 'يومياً'
        elif 'أسبوع' in text:
            slots['frequency_text'] = 'أسبوعياً'

    elif intent == SANADIntent.UPDATE_MEDICATION_STATUS:
        # Extract medication name - look for دواء/دوا/جرعة followed by name
        med_match = re.search(r'(?:دوا|دواء|جرعة)\s+(.+)', text)
        if med_match:
            med_name = med_match.group(1).strip()
            # Remove trailing status/time words
            med_name = re.sub(r'\s+(?:الساعة|في|الصبح|المساء|النهارده|اليوم|بكرة|غداً|إمبارح|امبارح|أخدت|اخدت|أخذت|ماخدتش|مأخدتش|نسيت|فوته|فوتني|سجل|تاكيد|تأكيد|انتهيت|خلصت|تممت).*$', '', med_name)
            # Filter out status/negation words
            status_words = {'أخدت', 'اخدت', 'أخذت', 'ماخدتش', 'مأخدتش', 'نسيت', 'فوته', 'فوتني', 'سجل', 'تاكيد', 'تأكيد', 'انتهيت', 'خلصت', 'تممت'}
            if med_name not in status_words and not re.match(r'^\d', med_name) and med_name:
                slots['medication_name'] = med_name
        # Determine dose status from text
        neg_words = {'ماخدتش', 'مأخدتش', 'ماخدتهاش', 'ما أخدتش', 'مااخدتش', 'اخدتش', 'لم آخذ', 'لم اخذ', 'نسيت', 'نسيان', 'فوته', 'فوتني', 'skipped', 'missed'}
        pos_words = {'أخدت', 'اخدت', 'أخذت', 'انتهيت', 'خلصت', 'تممت', 'سجل', 'تاكيد', 'تأكيد'}
        norm_text = text
        # Check for negation first
        if any(w in norm_text for w in neg_words):
            slots['dose_status'] = 'skipped'
        elif any(w in norm_text for w in pos_words):
            slots['dose_status'] = 'taken'
        # Extract time reference if any
        time_match = re.search(r'(?:الساعة|في|غداً|بكرة|الصبح|المساء|النهارده|اليوم)\s*([\d:]+(?:\s*(?:صباحاً|مساء|م))?)', text)
        if time_match:
            slots['time_ref'] = time_match.group(1)
        elif any(w in text for w in ['الصبح', 'النهارده', 'اليوم', 'بكرة', 'غداً', 'إمبارح', 'امبارح']):
            # Capture relative time references
            for w in ['الصبح', 'النهارده', 'اليوم', 'بكرة', 'غداً', 'إمبارح', 'امبارح']:
                if w in text:
                    slots['time_ref'] = w
                    break

    elif intent == SANADIntent.CREATE_APPOINTMENT:
        # Extract doctor name (after "عند" or "مع")
        doc_match = re.search(r'(?:عند|مع)\s+(?:دكتور|د\.|د)?\s*(\S+(?:\s+\S+)?)', text)
        if doc_match:
            slots['doctor_name'] = doc_match.group(1).strip()
        # Extract date/time
        time_match = re.search(r'(?:غداً|بكرة|بعد\s+\w+|الساعة|في)\s*([\d:]+(?:\s*(?:صباحاً|مساء|م))?)', text)
        if time_match:
            slots['date_time'] = time_match.group(1)
        elif 'غداً' in text or 'بكرة' in text:
            slots['date_time'] = 'غداً'

    elif intent == SANADIntent.GET_APPOINTMENTS:
        if 'غداً' in text or 'بكرة' in text:
            slots['date_filter'] = 'غداً'
        elif 'الأسبوع' in text:
            slots['date_filter'] = 'هذا الأسبوع'

    elif intent == SANADIntent.CANCEL_APPOINTMENT:
        doc_match = re.search(r'(?:عند|مع)\s+(?:دكتور|د\.|د)?\s*(\S+(?:\s+\S+)?)', text)
        if doc_match:
            slots['doctor_name'] = doc_match.group(1).strip()
        time_match = re.search(r'(?:غداً|بكرة|الساعة|في)\s*([\d:]+(?:\s*(?:صباحاً|مساء|م))?)', text)
        if time_match:
            slots['date_time'] = time_match.group(1)

    elif intent == SANADIntent.CALL_CONTACT:
        # Extract contact name
        contact_match = re.search(r'(?:اتصل|كلم|رن|هات)\s+(?:لي|بـ|على)?\s*(\S+(?:\s+\S+)?)', text)
        if contact_match:
            contact = contact_match.group(1).strip()
            # Remove leading "بـ", "ب", "لـ", "ل", "لي" if present
            contact = re.sub(r'^(?:بـ|ب|لـ|ل|لي)\s*', '', contact)
            # Filter out common false positives
            if contact not in {'الواتساب', 'التلجرام', 'الماسنجر', 'فيسبوك', 'انستا', 'واتساب', 'تلجرام', 'ماسنجر'}:
                slots['contact_name'] = contact

    elif intent == SANADIntent.SEND_MESSAGE:
        # Extract contact and message
        # Try MESSAGE_VERBS first (ارسل، ابعت، بعت، ارسل)
        contact_match = re.search(r'(?:ابعت|ابعث|بعت|ارسل)\s+(?:رسالة\s+)?(?:لـ|إلى)?\s*(\S+(?:\s+\S+)?)', text)
        # If not found, try CALL_VERBS (كلم، اتصل، رن، هات) - used when platform is specified
        if not contact_match:
            contact_match = re.search(r'(?:اتصل|كلم|رن|هات)\s+(?:رسالة\s+)?(?:لـ|إلى)?\s*(\S+(?:\s+\S+)?)', text)
        if contact_match:
            contact = contact_match.group(1).strip()
            # Remove leading "لـ", "ل", "بـ", "ب" if present
            contact = re.sub(r'^(?:لـ|ل|بـ|ب)\s*', '', contact)
            # Remove trailing prepositions/platform words (على، في، من، إلى، الواتساب، التلجرام، etc.)
            contact = re.sub(r'\s+(?:على|في|من|إلى|الواتساب|الواتس|التلجرام|التيليجرام|ماسنجر|فيسبوك|انستا|واتساب|واتس|تلجرام|تيليجرام).*$', '', contact)
            # Filter out platform/preposition words from contact name
            if contact not in {'واتساب', 'واتس', 'تلجرام', 'تيليجرام', 'ماسنجر', 'فيسبوك', 'انستا', 'سلاك', 'ايميل', 'بريد', 'على', 'في', 'من', 'إلى'}:
                slots['contact_name'] = contact
        # Message is everything after "أن" / "قول" / "أنه" / "بأن"
        msg_match = re.search(r'(?:أن|قول|بأن|انه)\s+(.+)', text)
        if msg_match:
            slots['message_preview'] = msg_match.group(1).strip()[:50]
        else:
            # Fallback: try to get message after platform mention
            msg_match = re.search(r'(?:واتساب|واتس|تلجرام|تيليجرام|ماسنجر|فيسبوك|انستا)\s+(.+)', text)
            if msg_match:
                slots['message_preview'] = msg_match.group(1).strip()[:50]

    return slots


def extract_slot_from_response(text: str, slot_name: str, intent: SANADIntent) -> str:
    """
    Extract a specific slot value from a follow-up response.
    More lenient - takes the whole response as the value for most slots.
    """
    text = text.strip()

    # For time slots, try to extract time
    if slot_name in ('time', 'date_time'):
        time_match = re.search(r'(\d{1,2}:\d{2}(?:\s*(?:صباحاً|مساء|م))?)', text)
        if time_match:
            return time_match.group(1)
        # Also check for "غداً", "بكرة", etc.
        for kw in ['غداً', 'بكرة', 'بعد غد', 'الجمعة', 'السبت', 'الأحد', 'الاثنين', 'الثلاثاء', 'الأربعاء', 'الخميس']:
            if kw in text:
                return kw
        return text  # Return whole text as fallback

    # For medication name, take first few words
    if slot_name == 'medication_name':
        words = text.split()
        return ' '.join(words[:3])

    # For doctor/contact name, take first few words
    if slot_name in ('doctor_name', 'contact_name'):
        words = text.split()
        return ' '.join(words[:4])

    # For message preview, take first 50 chars
    if slot_name == 'message_preview':
        return text[:50]

    # For confirmation, check yes/no
    if slot_name == 'confirmation':
        text_lower = text.lower()
        if any(w in text_lower for w in ['نعم', 'أيوة', 'ايوه', 'طبعاً', 'أكيد', 'موافق', 'yes', 'y', 'ok']):
            return 'نعم'
        if any(w in text_lower for w in ['لا', 'لأ', 'مش', 'إلغاء', 'الغاء', 'no', 'n', 'cancel']):
            return 'لا'
        return text

    # Default: return whole text
    return text


def format_response(intent: SANADIntent, slots: Dict[str, Any] = None, backend_result: Dict[str, Any] = None) -> str:
    """
    Format a response template with provided slots and optional backend result.
    Missing required slots will trigger follow-up question.
    Backend result can contain: status (success/failed/not_found/unavailable/missing_information),
    data, error_code, error_message.
    """
    if slots is None:
        slots = {}
    if backend_result is None:
        backend_result = {}

    template = RESPONSE_TEMPLATES.get(intent)
    if not template:
        return "عذراً، حدث خطأ في معالجة طلبك."

    # Get backend operation status
    status = backend_result.get("status", "success")

    # Handle backend error statuses first
    if status == "missing_information":
        return template.followup or "معلومات ناقصة، من فضلك أكمل البيانات المطلوبة."
    if status == "failed":
        return _get_failure_message(intent)
    if status == "not_found":
        return _get_not_found_message(intent, slots, backend_result)
    if status == "unavailable":
        return _get_unavailable_message(intent)
    if status == "empty":
        return _get_empty_message(intent)

    # For intents with custom backend handling, delegate to specific formatters
    if intent == SANADIntent.GET_MEDICATIONS:
        return _format_get_medications(slots, backend_result)
    elif intent == SANADIntent.GET_MEDICATION_SCHEDULE:
        return _format_get_medication_schedule(slots, backend_result)
    elif intent == SANADIntent.CREATE_MEDICATION_REMINDER:
        return _format_create_medication_reminder(slots, backend_result)
    elif intent == SANADIntent.UPDATE_MEDICATION_STATUS:
        return _format_update_medication_status(slots, backend_result)
    elif intent == SANADIntent.CREATE_APPOINTMENT:
        return _format_create_appointment(slots, backend_result)
    elif intent == SANADIntent.GET_APPOINTMENTS:
        return _format_get_appointments(slots, backend_result)
    elif intent == SANADIntent.CANCEL_APPOINTMENT:
        return _format_cancel_appointment(slots, backend_result)
    elif intent == SANADIntent.CALL_CONTACT:
        return _format_call_contact(slots, backend_result)
    elif intent == SANADIntent.SEND_MESSAGE:
        return _format_send_message(slots, backend_result)
    elif intent == SANADIntent.SOS:
        return _format_sos(slots, backend_result)
    elif intent == SANADIntent.CONFIRM_SOS:
        return _format_confirm_sos(slots, backend_result)

    # Check required slots (only for intents without custom handlers or when backend success but no data)
    missing = [s for s in template.required_slots if s not in slots or not slots[s]]
    if missing and template.followup:
        return template.followup

    # Fallback: fill template with available slots
    filled_slots = {k: slots.get(k, "") for k in template.required_slots + template.optional_slots}
    try:
        return template.template.format(**filled_slots)
    except KeyError:
        return template.template


def _get_failure_message(intent: SANADIntent) -> str:
    """Get generic failure message for an intent."""
    messages = {
        SANADIntent.GET_MEDICATIONS: "عذراً، حدث خطأ في جلب قائمة الأدوية. حاول تاني بعد شوية.",
        SANADIntent.GET_MEDICATION_SCHEDULE: "عذراً، حدث خطأ في جلب مواعيد الأدوية. حاول تاني بعد شوية.",
        SANADIntent.CREATE_MEDICATION_REMINDER: "عذراً، فشل إنشاء التذكير. حاول تاني أو تواصل مع الدعم.",
        SANADIntent.UPDATE_MEDICATION_STATUS: "عذراً، فشل تحديث حالة الدواء. حاول تاني.",
        SANADIntent.CREATE_APPOINTMENT: "عذراً، فشل حجز الموعد. حاول تاني أو تواصل مع العيادة مباشرة.",
        SANADIntent.GET_APPOINTMENTS: "عذراً، حدث خطأ في جلب المواعيد. حاول تاني بعد شوية.",
        SANADIntent.CANCEL_APPOINTMENT: "عذراً، فشل إلغاء الموعد. حاول تاني أو تواصل مع العيادة مباشرة.",
        SANADIntent.CALL_CONTACT: "عذراً، فشل إجراء المكالمة.",
        SANADIntent.SEND_MESSAGE: "عذراً، فشل إرسال الرسالة.",
    }
    return messages.get(intent, "عذراً، حدث خطأ في تنفيذ العملية.")


def _get_not_found_message(intent: SANADIntent, slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:
    """Get not_found message for an intent."""
    if intent == SANADIntent.UPDATE_MEDICATION_STATUS:
        medication_name = slots.get("medication_name", "") or backend_result.get("medication_name", "")
        return f"ملقناش دواء باسم {medication_name} في قائمتك." if medication_name else "تقصد أنهي دواء؟"
    elif intent == SANADIntent.CREATE_APPOINTMENT:
        doctor_name = slots.get("doctor_name", "") or backend_result.get("doctor_name", "")
        date_time = slots.get("date_time", "") or backend_result.get("date_time", "")
        return f"ملقناش موعد مع {doctor_name} في {date_time}." if doctor_name and date_time else "الموعد المطلوب مش موجود."
    elif intent == SANADIntent.CANCEL_APPOINTMENT:
        doctor_name = slots.get("doctor_name", "") or backend_result.get("doctor_name", "")
        date_time = slots.get("date_time", "") or backend_result.get("date_time", "")
        return f"ملقناش موعد مع {doctor_name} في {date_time}." if doctor_name and date_time else "الموعد المطلوب مش موجود."
    elif intent == SANADIntent.CALL_CONTACT:
        contact_name = slots.get("contact_name", "") or backend_result.get("contact_name", "")
        return f"ملقنش جهة اتصال باسم {contact_name}." if contact_name else "الجهة المطلوبة مش موجودة."
    elif intent == SANADIntent.SEND_MESSAGE:
        contact_name = slots.get("contact_name", "") or backend_result.get("contact_name", "")
        return f"ملقنش جهة اتصال باسم {contact_name}." if contact_name else "الجهة المطلوبة مش موجودة."
    return "العنصر المطلوب غير موجود."


def _get_unavailable_message(intent: SANADIntent) -> str:
    """Get unavailable message for an intent."""
    if intent == SANADIntent.CREATE_MEDICATION_REMINDER:
        return "خدمة التذكيرات غير متاحة حالياً. حاول تاني بعد شوية."
    elif intent == SANADIntent.CREATE_APPOINTMENT:
        return "الموعد المطلوب غير متاح، جرب وقت تاني."
    return "الخدمة غير متاحة حالياً."


def _get_empty_message(intent: SANADIntent) -> str:
    """Get empty result message for an intent."""
    if intent == SANADIntent.GET_MEDICATIONS:
        return "مفيش أدوية مسجلة عندك حاليًا."
    elif intent == SANADIntent.GET_MEDICATION_SCHEDULE:
        return "مفيش مواعيد أدوية مسجلة عندك."
    elif intent == SANADIntent.GET_APPOINTMENTS:
        return "لا توجد مواعيد قادمة."
    return "لا توجد بيانات."


def _format_get_medications(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:
    """Format response for GET_MEDICATIONS with backend result handling."""
    status = backend_result.get("status", "success")

    # Try to get medication list from backend data (array of medication objects)
    # Accept "data" (direct array or object with "medications" key), "medications" keys
    data = backend_result.get("data", [])
    if isinstance(data, dict):
        # Handle nested structure: {"medications": [...]}
        meds = data.get("medications", [])
    elif isinstance(data, list):
        meds = data
    else:
        meds = backend_result.get("medications", [])
    if not meds:
        meds = slots.get("medication_list", []) if isinstance(slots.get("medication_list"), list) else []

    # Convert medication objects to display string
    def format_med_list(meds_list):
        if not meds_list:
            return ""
        parts = []
        for m in meds_list:
            if isinstance(m, dict):
                name = m.get("name", "")
                dosage = m.get("dosage", "")
                times = m.get("times", [])
                time_str = f" ({', '.join(times)})" if times else ""
                dose_str = f" {dosage}" if dosage else ""
                parts.append(f"{name}{dose_str}{time_str}")
            else:
                parts.append(str(m))
        return "، ".join(parts)

    medication_display = format_med_list(meds)

    if status == "not_found" or status == "empty" or not medication_display:
        return "مفيش أدوية مسجلة عندك حاليًا."
    elif status == "failed":
        return "عذراً، حدث خطأ في جلب قائمة الأدوية. حاول تاني بعد شوية."
    else:
        return f"دي قائمة أدويتك المسجلة عندنا: {medication_display}"


def _format_get_medication_schedule(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:
    """Format response for GET_MEDICATION_SCHEDULE with backend result handling."""
    status = backend_result.get("status", "success")

    # Try to get medication list from backend data
    data = backend_result.get("data", [])
    if isinstance(data, dict):
        # Handle nested structure: {"schedules": [...]} or {"medications": [...]}
        meds = data.get("schedules", []) or data.get("medications", [])
    elif isinstance(data, list):
        meds = data
    else:
        meds = backend_result.get("schedules", []) or backend_result.get("medications", [])
    if not meds:
        meds = slots.get("medication_list", []) if isinstance(slots.get("medication_list"), list) else []

    # Convert medication objects to display string
    def format_med_list(meds_list):
        if not meds_list:
            return ""
        parts = []
        for m in meds_list:
            if isinstance(m, dict):
                name = m.get("name", "") or m.get("medication", "")
                times = m.get("times", [])
                time_str = f" ({', '.join(times)})" if times else ""
                parts.append(f"{name}{time_str}")
            else:
                parts.append(str(m))
        return "، ".join(parts)

    medication_display = format_med_list(meds)
    next_dose_info = slots.get("next_dose_info", "") or backend_result.get("next_dose_info", "")

    if status == "not_found" or status == "empty" or not medication_display:
        return "مفيش مواعيد أدوية مسجلة عندك."
    elif status == "failed":
        return "عذراً، حدث خطأ في جلب مواعيد الأدوية. حاول تاني بعد شوية."
    else:
        parts = [f"دي مواعيد أدويتك: {medication_display}"]
        if next_dose_info:
            parts.append(next_dose_info)
        return ". ".join(parts)


def _format_create_medication_reminder(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:
    """Format response for CREATE_MEDICATION_REMINDER with backend result handling."""
    status = backend_result.get("status", "success")
    medication_name = slots.get("medication_name", "") or backend_result.get("medication_name", "") or backend_result.get("data", {}).get("medication_name", "")
    time = slots.get("time", "") or backend_result.get("time", "") or backend_result.get("data", {}).get("time", "")
    frequency_text = slots.get("frequency_text", "") or backend_result.get("frequency_text", "") or backend_result.get("data", {}).get("frequency_text", "")

    if status == "failed":
        return "عذراً، فشل إنشاء التذكير. حاول تاني أو تواصل مع الدعم."
    elif status == "unavailable":
        return "خدمة التذكيرات غير متاحة حالياً. حاول تاني بعد شوية."
    elif status == "missing_information":
        template = RESPONSE_TEMPLATES.get(SANADIntent.CREATE_MEDICATION_REMINDER)
        return template.followup if template and template.followup else "ما اسم الدواء وموعد التذكير؟"

    # Check required slots from template (medication_name, time are required)
    template = RESPONSE_TEMPLATES.get(SANADIntent.CREATE_MEDICATION_REMINDER)
    if template:
        missing = [s for s in template.required_slots if not (slots.get(s) or backend_result.get(s) or (isinstance(backend_result.get("data"), dict) and backend_result.get("data", {}).get(s)))]
        if missing:
            return template.followup

    # All required slots present
    if medication_name and time:
        parts = [f"تم إنشاء تذكير دواء {medication_name} في {time}"]
        if frequency_text:
            parts.append(frequency_text)
        return ". ".join(parts) + "."
    else:
        return template.followup if template and template.followup else "ما اسم الدواء وموعد التذكير؟"


def _format_update_medication_status(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:
    """Format response for UPDATE_MEDICATION_STATUS with backend result handling."""
    status = backend_result.get("status", "success")
    # Accept both medication_name and medication as slot keys
    medication_name = (slots.get("medication_name") or slots.get("medication") or
                       backend_result.get("medication_name") or backend_result.get("medication") or "")
    # Accept both dose_status and status as slot keys
    dose_status = (slots.get("dose_status") or slots.get("status") or
                   backend_result.get("dose_status") or backend_result.get("status") or "")
    details = slots.get("details", "") or backend_result.get("details", "")

    if status == "failed":
        return "عذراً، فشل تحديث حالة الدواء. حاول تاني."
    elif status == "not_found":
        return f"ملقناش دواء باسم {medication_name} في قائمتك." if medication_name else "تقصد أنهي دواء؟"
    elif status == "missing_information":
        template = RESPONSE_TEMPLATES.get(SANADIntent.UPDATE_MEDICATION_STATUS)
        return template.followup if template and template.followup else "تقصد أنهي دواء؟"

    # Check required slots from template (medication_name, dose_status are required)
    template = RESPONSE_TEMPLATES.get(SANADIntent.UPDATE_MEDICATION_STATUS)
    if template:
        missing = [s for s in template.required_slots if not (slots.get(s) or backend_result.get(s))]
        # Handle alias keys
        if "medication_name" in missing and (slots.get("medication") or backend_result.get("medication")):
            missing.remove("medication_name")
        if "dose_status" in missing and (slots.get("status") or backend_result.get("status")):
            missing.remove("dose_status")
        if missing:
            return template.followup

    # Build status text based on dose_status
    if dose_status == "taken":
        status_text = "تم تسجيل إنك أخدت"
    elif dose_status == "skipped":
        status_text = "تم تسجيل إنك ماخدتش جرعة"
    else:
        status_text = "تم تحديث حالة"

    parts = [f"{status_text} {medication_name}"]
    if details:
        parts.append(details)
    return ". ".join(parts) + "."


def _format_create_appointment(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:
    """Format response for CREATE_APPOINTMENT with backend result handling."""
    status = backend_result.get("status", "success")
    doctor_name = slots.get("doctor_name", "") or backend_result.get("doctor_name", "")
    date_time = slots.get("date_time", "") or backend_result.get("date_time", "")
    location_text = slots.get("location_text", "") or backend_result.get("location_text", "")

    if status == "failed":
        return "عذراً، فشل حجز الموعد. حاول تاني أو تواصل مع العيادة مباشرة."
    elif status == "unavailable":
        return f"عذراً، الدكتور {doctor_name} غير متاح في {date_time}." if doctor_name and date_time else "الموعد المطلوب غير متاح، جرب وقت تاني."
    elif status == "alternative_proposed":
        alt_time = backend_result.get("alternative_time", "")
        alt_doctor = backend_result.get("alternative_doctor", "")
        return f"الموعد محجوز، لكن الدكتور {doctor_name} غير متاح في {date_time}. متاح: {alt_doctor} في {alt_time}."
    elif status == "missing_information":
        template = RESPONSE_TEMPLATES.get(SANADIntent.CREATE_APPOINTMENT)
        return template.followup if template and template.followup else "مع من الموعد ومتى?"

    # Check required slots from template (doctor_name, date_time are required)
    template = RESPONSE_TEMPLATES.get(SANADIntent.CREATE_APPOINTMENT)
    if template:
        missing = [s for s in template.required_slots if not (slots.get(s) or backend_result.get(s))]
        if missing:
            return template.followup

    # All required slots present
    if doctor_name and date_time:
        parts = [f"تم حجز موعد مع {doctor_name} في {date_time}"]
        if location_text:
            parts.append(location_text)
        return ". ".join(parts) + "."
    else:
        return template.followup if template and template.followup else "مع من الموعد ومتى?"



def _format_get_appointments(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:
    """Format response for GET_APPOINTMENTS with backend result handling."""
    status = backend_result.get("status", "success")

    # Try to get appointments from backend data (array of appointment objects)
    data = backend_result.get("data", [])
    if isinstance(data, dict):
        appointments = data.get("appointments", [])
    elif isinstance(data, list):
        appointments = data
    else:
        appointments = backend_result.get("appointments", [])

    # Fallback to appointments_list string if no structured data
    appointments_list = slots.get("appointments_list", "") or backend_result.get("appointments_list", "")
    if not appointments and appointments_list:
        # Use the string directly
        pass
    elif appointments:
        # Convert appointment objects to display string
        parts = []
        for appt in appointments:
            if isinstance(appt, dict):
                doctor = appt.get("doctor", appt.get("doctor_name", ""))
                time = appt.get("time", appt.get("date_time", ""))
                location = appt.get("location", appt.get("location_text", ""))
                appt_str = f"{doctor} في {time}"
                if location:
                    appt_str += f" ({location})"
                parts.append(appt_str)
            else:
                parts.append(str(appt))
        appointments_list = "، ".join(parts)

    no_appointments_text = slots.get("no_appointments_text", "") or backend_result.get("no_appointments_text", "")
    date_filter = slots.get("date_filter", "") or backend_result.get("date_filter", "")

    if status == "failed":
        return "عذراً، حدث خطأ في جلب المواعيد. حاول تاني بعد شوية."
    elif status == "empty" or not appointments_list:
        text = no_appointments_text or "لا توجد مواعيد قادمة"
        if date_filter:
            text = f"مفيش مواعيد {date_filter}"
        return text
    elif appointments_list:
        return f"مواعيدك القادمة: {appointments_list}"
    else:
        return "لا توجد مواعيد قادمة"


def _format_cancel_appointment(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:
    """Format response for CANCEL_APPOINTMENT with backend result handling."""
    status = backend_result.get("status", "success")
    doctor_name = slots.get("doctor_name", "") or backend_result.get("doctor_name", "")
    date_time = slots.get("date_time", "") or backend_result.get("date_time", "")
    confirmation = slots.get("confirmation", "") or backend_result.get("confirmation", "")

    if status == "failed":
        return "عذراً، فشل إلغاء الموعد. حاول تاني أو تواصل مع العيادة مباشرة."
    elif status == "not_found":
        return f"ملقناش موعد مع {doctor_name} في {date_time}." if doctor_name and date_time else "الموعد المطلوب مش موجود."
    elif status == "missing_information":
        template = RESPONSE_TEMPLATES.get(SANADIntent.CANCEL_APPOINTMENT)
        return template.followup if template and template.followup else "أي موعد تريد إلغاءه?"

    # Check required slots from template (doctor_name, date_time are required)
    template = RESPONSE_TEMPLATES.get(SANADIntent.CANCEL_APPOINTMENT)
    if template:
        missing = [s for s in template.required_slots if not (slots.get(s) or backend_result.get(s))]
        if missing:
            return template.followup

    # All required slots present
    if doctor_name and date_time:
        parts = [f"تم إلغاء موعدك مع {doctor_name} في {date_time}"]
        if confirmation:
            parts.append(confirmation)
        return ". ".join(parts) + "."
    else:
        return template.followup if template and template.followup else "أي موعد تريد إلغاءه?"



def _format_call_contact(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:
    """Format response for CALL_CONTACT with backend result handling."""
    status = backend_result.get("status", "success")
    contact_name = slots.get("contact_name", "") or backend_result.get("contact_name", "")

    if status == "failed":
        return f"عذراً، فشل الاتصال بـ {contact_name}. تأكد من الرقم وحاول تاني." if contact_name else "عذراً، فشل إجراء المكالمة."
    elif status == "not_found":
        return f"ملقنش جهة اتصال باسم {contact_name}." if contact_name else "الجهة المطلوبة مش موجودة."
    elif status == "missing_information":
        template = RESPONSE_TEMPLATES.get(SANADIntent.CALL_CONTACT)
        return template.followup if template and template.followup else "من تريد الاتصال به؟"

    # Backend says success, but check if we have required info
    if contact_name:
        return f"جاري الاتصال بـ {contact_name}..."
    else:
        # Missing required info - ask followup
        template = RESPONSE_TEMPLATES.get(SANADIntent.CALL_CONTACT)
        return template.followup if template and template.followup else "من تريد الاتصال به؟"


def _format_send_message(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:
    """Format response for SEND_MESSAGE with backend result handling."""
    status = backend_result.get("status", "success")
    contact_name = slots.get("contact_name", "") or backend_result.get("contact_name", "")
    message_preview = slots.get("message_preview", "") or backend_result.get("message_preview", "")

    if status == "failed":
        return f"عذراً، فشل إرسال الرسالة لـ {contact_name}. حاول تاني." if contact_name else "عذراً، فشل إرسال الرسالة."
    elif status == "not_found":
        return f"ملقنش جهة اتصال باسم {contact_name}." if contact_name else "الجهة المطلوبة مش موجودة."
    elif status == "missing_information":
        template = RESPONSE_TEMPLATES.get(SANADIntent.SEND_MESSAGE)
        return template.followup if template and template.followup else "لمن تريد إرسال الرسالة وماذا تكتب؟"

    # Check required slots from template (both contact_name AND message_preview are required)
    template = RESPONSE_TEMPLATES.get(SANADIntent.SEND_MESSAGE)
    if template:
        missing = [s for s in template.required_slots if not (slots.get(s) or backend_result.get(s))]
        if missing:
            return template.followup

    # All required slots present
    if contact_name and message_preview:
        return f"تم إرسال رسالتك إلى {contact_name}: \"{message_preview}\""
    elif contact_name:
        return f"تم إرسال رسالتك إلى {contact_name}."
    elif message_preview:
        return f"تم إرسال رسالتك: \"{message_preview}\""
    else:
        return template.followup if template and template.followup else "لمن تريد إرسال الرسالة وماذا تكتب؟"


def _format_sos(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:
    """Format response for SOS with backend result handling."""
    status = backend_result.get("status", "success")
    emergency_number = slots.get("emergency_number", "") or backend_result.get("emergency_number", "123")
    location = slots.get("location", "") or backend_result.get("location", "")
    emergency_contacts = slots.get("emergency_contacts", "") or backend_result.get("emergency_contacts", "")

    if status == "failed":
        return f"تحذير: فشل تفعيل الطوارئ. اتصل بـ {emergency_number} مباشرة!"

    parts = [f"تم تفعيل وضع الطوارئ. جاري الاتصال بالطوارئ ({emergency_number})"]
    if location:
        parts.append(f"وإرسال موقعك: {location}")
    if emergency_contacts:
        parts.append(f"لجهات الاتصال: {emergency_contacts}")
    return ". ".join(parts) + "."


def _format_confirm_sos(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:
    """Format response for CONFIRM_SOS with backend result handling."""
    emergency_number = slots.get("emergency_number", "") or backend_result.get("emergency_number", "123")
    emergency_contacts = slots.get("emergency_contacts", "") or backend_result.get("emergency_contacts", "")

    parts = [f"يبدو أنك في موقف طارئ. هل تريدني أن أتصل بالطوارئ ({emergency_number})"]
    if emergency_contacts:
        parts.append(f"أو بأحد جهات الاتصال: {emergency_contacts}")
    parts.append(' قل "نعم" للتأكيد أو "لا" للإلغاء.')  # Leading space for proper join
    return " ".join(parts)


def get_followup_question(intent: SANADIntent) -> Optional[str]:
    """Get the follow-up question for an intent if slots are missing."""
    template = RESPONSE_TEMPLATES.get(intent)
    return template.followup if template else None


# ============================================================
# CONVENIENCE: All intents list for validation
# ============================================================

ALL_INTENTS = list(SANADIntent)


if __name__ == "__main__":
    # Quick test
    print("=== SANAD Response Templates Test ===\n")

    for intent in ALL_INTENTS:
        print(f"--- {intent.value} ---")
        resp = format_response(intent, {})
        print(f"Default: {resp[:100]}...")
        print()

    # Test with slots
    print("--- With slots ---")
    print(format_response(SANADIntent.CREATE_MEDICATION_REMINDER, {
        "medication_name": "دواء الضغط",
        "time": "الساعة 8 صباحاً",
        "frequency_text": "يومياً"
    }))
    print()
    print(format_response(SANADIntent.CREATE_APPOINTMENT, {
        "doctor_name": "دكتور أحمد",
        "date_time": "غداً الساعة 10",
        "location_text": "في عيادة القلب"
    }))