with open('response_templates.py', 'r', encoding='utf-8') as f:
    content = f.read()

old = '''def _format_create_appointment(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:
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

    # Backend says success, but check if we have required info
    if doctor_name and date_time:
        parts = [f"تم حجز موعد مع {doctor_name} في {date_time}"]
        if location_text:
            parts.append(location_text)
        return ". ".join(parts) + "."
    else:
        # Missing required info - ask followup
        template = RESPONSE_TEMPLATES.get(SANADIntent.CREATE_APPOINTMENT)
        return template.followup if template and template.followup else "مع من الموعد ومتى?"


def _format_get_appointments'''

new = '''def _format_create_appointment(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:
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


def _format_get_appointments'''

if old in content:
    content = content.replace(old, new)
    with open('response_templates.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print('Replaced successfully')
else:
    print('Not found')
    idx = content.find('def _format_create_appointment')
    print('Found at:', idx)
    print('Next 50 chars:', repr(content[idx:idx+50]))