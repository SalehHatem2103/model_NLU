with open('response_templates.py', 'r', encoding='utf-8') as f:
    content = f.read()

old = (
'def _format_create_appointment(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:\n'
'    """Format response for CREATE_APPOINTMENT with backend result handling."""\n'
'    status = backend_result.get("status", "success")\n'
'    doctor_name = slots.get("doctor_name", "") or backend_result.get("doctor_name", "")\n'
'    date_time = slots.get("date_time", "") or backend_result.get("date_time", "")\n'
'    location_text = slots.get("location_text", "") or backend_result.get("location_text", "")\n'
'\n'
'    if status == "failed":\n'
'        return "عذراً، فشل حجز الموعد. حاول تاني أو تواصل مع العيادة مباشرة."\n'
'    elif status == "unavailable":\n'
'        return f"عذراً، الدكتور {doctor_name} غير متاح في {date_time}." if doctor_name and date_time else "الموعد المطلوب غير متاح، جرب وقت تاني."\n'
'    elif status == "alternative_proposed":\n'
'        alt_time = backend_result.get("alternative_time", "")\n'
'        alt_doctor = backend_result.get("alternative_doctor", "")\n'
'        return f"الموعد محجوز، لكن الدكتور {doctor_name} غير متاح في {date_time}. متاح: {alt_doctor} في {alt_time}."\n'
'    elif status == "missing_information":\n'
'        template = RESPONSE_TEMPLATES.get(SANADIntent.CREATE_APPOINTMENT)\n'
'        return template.followup if template and template.followup else "مع من الموعد ومتى؟"\n'
'\n'
'    # Backend says success, but check if we have required info\n'
'    if doctor_name and date_time:\n'
'        parts = [f"تم حجز موعد مع {doctor_name} في {date_time}"]\n'
'        if location_text:\n'
'            parts.append(location_text)\n'
'        return ". ".join(parts) + "."\n'
'    else:\n'
'        # Missing required info - ask followup\n'
'        template = RESPONSE_TEMPLATES.get(SANADIntent.CREATE_APPOINTMENT)\n'
'        return template.followup if template and template.followup else "مع من الموعد ومتى?"\n'
'\n'
)

new = (
'def _format_create_appointment(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:\n'
'    """Format response for CREATE_APPOINTMENT with backend result handling."""\n'
'    status = backend_result.get("status", "success")\n'
'    doctor_name = slots.get("doctor_name", "") or backend_result.get("doctor_name", "")\n'
'    date_time = slots.get("date_time", "") or backend_result.get("date_time", "")\n'
'    location_text = slots.get("location_text", "") or backend_result.get("location_text", "")\n'
'\n'
'    if status == "failed":\n'
'        return "عذراً، فشل حجز الموعد. حاول تاني أو تواصل مع العيادة مباشرة."\n'
'    elif status == "unavailable":\n'
'        return f"عذراً، الدكتور {doctor_name} غير متاح في {date_time}." if doctor_name and date_time else "الموعد المطلوب غير متاح، جرب وقت تاني."\n'
'    elif status == "alternative_proposed":\n'
'        alt_time = backend_result.get("alternative_time", "")\n'
'        alt_doctor = backend_result.get("alternative_doctor", "")\n'
'        return f"الموعد محجوز، لكن الدكتور {doctor_name} غير متاح في {date_time}. متاح: {alt_doctor} في {alt_time}."\n'
'    elif status == "missing_information":\n'
'        template = RESPONSE_TEMPLATES.get(SANADIntent.CREATE_APPOINTMENT)\n'
'        return template.followup if template and template.followup else "مع من الموعد ومتى?"\n'
'\n'
'    # Check required slots from template (doctor_name, date_time are required)\n'
'    template = RESPONSE_TEMPLATES.get(SANADIntent.CREATE_APPOINTMENT)\n'
'    if template:\n'
'        missing = [s for s in template.required_slots if not (slots.get(s) or backend_result.get(s))]\n'
'        if missing:\n'
'            return template.followup\n'
'\n'
'    # All required slots present\n'
'    if doctor_name and date_time:\n'
'        parts = [f"تم حجز موعد مع {doctor_name} في {date_time}"]\n'
'        if location_text:\n'
'            parts.append(location_text)\n'
'        return ". ".join(parts) + "."\n'
'    else:\n'
'        return template.followup if template and template.followup else "مع من الموعد ومتى?"\n'
'\n'
)

if old in content:
    content = content.replace(old, new)
    with open('response_templates.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print('Replaced successfully')
else:
    print('Not found - old not in content')
    idx = content.find('def _format_create_appointment')
    print('Actual content at idx:')
    print(repr(content[idx:idx+len(old)]))