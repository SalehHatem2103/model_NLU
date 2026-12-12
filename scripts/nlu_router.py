import os, json
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
from pathlib import Path
import torch
from route_command import rule_route, normalize, candidates, EXCLUDE, NON_COMM_EXCLUDE
from sos_gate import gate

ROOT = Path(__file__).parent.parent
KANDIL = str(ROOT / "models/kandil7_marbert")
MASSIVE = str(ROOT / "models/ARBERTv2_C_inv_freq")
CONFIRM_CONF = 0.95        # موديل قال طوارئ بثقة عالية من غير كلمات = تأكيد (مش SOS مباشر)
MASSIVE_MIN_CONF = 0.5     # أقل من كده = UNCLEAR (العتبة بتتقاس على validation)

KANDIL_MAP = {"call_contact": "CALL_CONTACT",              # الـ backend يحدد لو الاسم المرافق
              "send_whatsapp": "SEND_MESSAGE", "send_voice_message": "SEND_MESSAGE"}
MASSIVE_MAP = {"calendar_query": "GET_APPOINTMENTS",
               "calendar_set": "CREATE_APPOINTMENT",
               "calendar_remove": "CANCEL_APPOINTMENT"}

# Medication intents from rule-based classification
MEDICATION_INTENTS = {
    "GET_MEDICATIONS",
    "GET_MEDICATION_SCHEDULE",
    "CREATE_MEDICATION_REMINDER",
    "UPDATE_MEDICATION_STATUS",
    "MANAGE_MEDICATION",  # legacy, kept for backward compatibility
}

VF = Path("data/derived/veto_labels.json")
VETO = set(json.loads(VF.read_text(encoding="utf-8"))["veto"]) if VF.exists() else set()

# جميع التوكنات المقارنة ضد allc التي هي مُ naturaleza، فالمجموعات المحلية تُطبيع أيضًا
CALL_VERBS = {normalize(w) for w in {"اتصل", "كلم", "رن", "هات", "تكلم", "اتكلم", "هاتلي", "هاتلى"}}
APPT_WORDS = {normalize(w) for w in {"حجز", "احجز", "موعد", "ميعاد", "مواعيد"}}
# خدمات طوارئ تُتصل بها via تليفون -> CALL_CONTACT مش SOS
# (مطبوعة بشكلها المطبعي وبعدnormalize: ة->ه، إ->ا، البادئات تُحذف عبر candidates)
EMERGENCY_SERVICES = {normalize(w) for w in {"إسعاف", "الاسعاف", "اسعاف", "المستشفى", "المستشفا", "العيادة", "الصيدلية"}}
# كلمات طبية/صحية لتحديد ما إذا كان الحجز طبيًا
MEDICAL_CTX = {normalize(w) for w in {"دكتور", "طبيب", "عيادة", "مستشفى", "صيدلية", "صيدلي", "دوا", "دواء", "فحص", "كشف", "ضغط", "سكر", "قلب", "أسنان"}}

# Model prediction functions - will be set by API on startup
_predict_kandil = None
_predict_massive = None


def set_predict_functions(predict_kandil, predict_massive):
    """Set prediction functions from API model loader."""
    global _predict_kandil, _predict_massive
    _predict_kandil = predict_kandil
    _predict_massive = predict_massive


def _predict_massive_wrapper(text, max_len):
    """Wrapper for MASSIVE model prediction."""
    if _predict_massive is None:
        raise RuntimeError("MASSIVE model prediction function not set. Call set_predict_functions() first.")
    return _predict_massive(text, max_len)


def _predict_kandil_wrapper(text, max_len):
    """Wrapper for Kandil7 model prediction."""
    if _predict_kandil is None:
        raise RuntimeError("Kandil7 model prediction function not set. Call set_predict_functions() first.")
    return _predict_kandil(text, max_len)


# Load models on module import - DISABLED, use set_predict_functions() instead
# _load_models()

def route(text):
    r = rule_route(text)
    if r:
        return {"intent": r[0], "source": "rule", "detail": r[1], "conf": None}

    ntok = len(normalize(text).split())
    toks = set(normalize(text).split())
    allc = set().union(*[candidates(t) for t in toks]) if toks else set()

    # الاتصال بسيارة إسعاف -> CALL_CONTACT (خدمة طوارئ تُتصل بها تليفونياً، مش استغاثة مباشرة)
    # استخدام AMBULANCE_WORDS من EMERGENCY_SERVICES (مُطبيع)
    AMBULANCE_WORDS = {"إسعاف", "الاسعاف", "اسعاف"}
    if allc & CALL_VERBS and (allc & AMBULANCE_WORDS):
        return {"intent": "CALL_CONTACT", "source": "rule", "detail": "call+ambulance", "conf": None}

    # إذا كانت كلمات استثناء غير طبية وخرجت من القواعد -> OUT_OF_SCOPE
    # (يُستثنى أفعال التواصل مثل اتصل/كلم/اكتب لأنها تُترك للموديل)
    if allc & NON_COMM_EXCLUDE and not (allc & MEDICAL_CTX):
        return {"intent": "OUT_OF_SCOPE", "source": "rule", "detail": "non-medical-exclude", "conf": None}

    # أوامر الاتصال بخدمات طبية أخرى -> CALL_CONTACT (تليفون مش استغاثة)
    if allc & CALL_VERBS and allc & EMERGENCY_SERVICES:
        return {"intent": "CALL_CONTACT", "source": "rule", "detail": "call+emergency-service", "conf": None}

    # "هات لي دكتور/طبيب/صيدلي" -> CALL_CONTACT (طلب اتصال بطبيب/خدمة طبية)
    if allc & {normalize(w) for w in {"هات", "هاتلي", "هاتلى"}} and allc & MEDICAL_CTX:
        return {"intent": "CALL_CONTACT", "source": "rule", "detail": "hat+medical", "conf": None}

    # "كلم ... على التلجرام/تيليجرام/التليجرام/واتساب" -> SEND_MESSAGE (منصة رسائل)
    if allc & CALL_VERBS and allc & {normalize(w) for w in {"تلجرام", "تيليجرام", "تليجرام", "واتساب", "واتس", "ماسنجر", "فيسبوك"}}:
        return {"intent": "SEND_MESSAGE", "source": "rule", "detail": "call-verb+message-platform", "conf": None}

    # "أتكلم مع / تكلم مع / عايز أكلم" + سياق طبي -> CALL_CONTACT
    # (قبل gate و Kandil7 عشان النموذج ممكن يصنفها emergency بالخطأ)
    if allc & CALL_VERBS and {normalize(w) for w in {"مع", "ل"}}.intersection(allc) and allc & MEDICAL_CTX:
        return {"intent": "CALL_CONTACT", "source": "rule", "detail": "call-verb+with+medical", "conf": None}

    g = gate(text)
    if g == "STRONG":
        return {"intent": "SOS", "source": "gate", "detail": "strong-keyword", "conf": None}

    # أوامر الاتصال (من غير كلمة حجز/موعد): الطوارئ الخفيفة الأول، بعدين Kandil7 قبل MASSIVE
    # يُستثنى أفعال التواصل من الاستثناء العام (NON_COMM_EXCLUDE) عشان المكالمة/الرسالة لا تُصنّف غير طبيّة
    # استخدام allc (الموسع بـ candidates) بدلاً من toks عشان نمسك الأفعال مع بادئات/نهايات
    if allc & CALL_VERBS and not (allc & APPT_WORDS) and not (allc & NON_COMM_EXCLUDE):
        if g == "SOFT":
            return {"intent": "CONFIRM_SOS", "source": "gate", "detail": "call-verb+soft-emergency", "conf": None}
        k0, kc0 = _predict_kandil_wrapper(text, 32)
        if k0 == "call_contact":
            return {"intent": "CALL_CONTACT", "source": "kandil7", "detail": "call-verb", "conf": kc0}

    m, mc = _predict_massive_wrapper(text, 48)
    if m in MASSIVE_MAP:
        # إذا كان الحجز غير طبي (مطعم، فندق، هدية، إلخ) -> OUT_OF_SCOPE
        has_medical = bool(allc & MEDICAL_CTX)
        if not has_medical and mc >= MASSIVE_MIN_CONF:
            return {"intent": "OUT_OF_SCOPE", "source": "massive", "detail": f"{m} non-medical", "conf": mc}
        if ntok < 2 or mc < MASSIVE_MIN_CONF:
            return {"intent": "UNCLEAR", "source": "massive", "detail": f"{m} conf={mc:.2f} tokens={ntok}", "conf": mc}
        return {"intent": MASSIVE_MAP[m], "source": "massive", "detail": m, "conf": mc}
    k, kc = _predict_kandil_wrapper(text, 32)
    if k == "emergency" and g == "SOFT":
        return {"intent": "CONFIRM_SOS", "source": "kandil7", "detail": "emergency/SOFT", "conf": kc}
    if m in VETO:
        return {"intent": "OUT_OF_SCOPE", "source": "veto", "detail": f"massive={m} kandil7={k}", "conf": None}
    # تم إزالة: fallback طوارئ بثقة عالية من غير كلمات gate (كان يسبب false positives)
    # if k == "emergency" and kc >= CONFIRM_CONF:
    #     return {"intent": "CONFIRM_SOS", "source": "kandil7", "detail": "emergency/no-keyword", "conf": kc}
    if k in KANDIL_MAP:
        return {"intent": KANDIL_MAP[k], "source": "kandil7", "detail": k, "conf": kc}
    return {"intent": "OUT_OF_SCOPE", "source": "none", "detail": f"kandil7={k} massive={m}", "conf": None}

if __name__ == "__main__":
    import sys
    for t in sys.argv[1:] or ["فكرني بالدواء", "عندي دكتور النهارده؟", "اتصل بالمرافق", "الحقني",
                              "عايز احجز عند الدكتور", "ألغي موعدي عند الدكتور", "افتح اليوتيوب", "أنا تعبان"]:
        r = route(t)
        print(f"{t} -> {r['intent']} [{r['source']}: {r['detail']}]")
    sys.stdout.flush()