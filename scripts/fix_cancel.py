with open('response_templates.py', 'r', encoding='utf-8') as f:
    content = f.read()

start = content.find('def _format_cancel_appointment')
end = content.find('\ndef _format_get_appointments', start)

# If _format_get_appointments is before _format_cancel_appointment, find the next function
if end < start:
    end = content.find('\ndef _', start + 1)

print(f'start={start}, end={end}')

new_func = (
'def _format_cancel_appointment(slots: Dict[str, Any], backend_result: Dict[str, Any]) -> str:\n'
'    """Format response for CANCEL_APPOINTMENT with backend result handling."""\n'
'    status = backend_result.get("status", "success")\n'
'    doctor_name = slots.get("doctor_name", "") or backend_result.get("doctor_name", "")\n'
'    date_time = slots.get("date_time", "") or backend_result.get("date_time", "")\n'
'    confirmation = slots.get("confirmation", "") or backend_result.get("confirmation", "")\n'
'\n'
'    if status == "failed":\n'
'        return "عذراً، فشل إلغاء الموعد. حاول تاني أو تواصل مع العيادة مباشرة."\n'
'    elif status == "not_found":\n'
'        return f"ملقناش موعد مع {doctor_name} في {date_time}." if doctor_name and date_time else "الموعد المطلوب مش موجود."\n'
'    elif status == "missing_information":\n'
'        template = RESPONSE_TEMPLATES.get(SANADIntent.CANCEL_APPOINTMENT)\n'
'        return template.followup if template and template.followup else "أي موعد تريد إلغاءه?"\n'
'\n'
'    # Check required slots from template (doctor_name, date_time are required)\n'
'    template = RESPONSE_TEMPLATES.get(SANADIntent.CANCEL_APPOINTMENT)\n'
'    if template:\n'
'        missing = [s for s in template.required_slots if not (slots.get(s) or backend_result.get(s))]\n'
'        if missing:\n'
'            return template.followup\n'
'\n'
'    # All required slots present\n'
'    if doctor_name and date_time:\n'
'        parts = [f"تم إلغاء موعدك مع {doctor_name} في {date_time}"]\n'
'        if confirmation:\n'
'            parts.append(confirmation)\n'
'        return ". ".join(parts) + "."\n'
'    else:\n'
'        return template.followup if template and template.followup else "أي موعد تريد إلغاءه?"\n'
'\n'
'\n'
)

content = content[:start] + new_func + content[end:]

with open('response_templates.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Replaced successfully')