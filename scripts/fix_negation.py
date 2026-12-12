with open('scripts/route_command.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Add "ماخدتهاش" to STATUS_NEGATION_WORDS
old_negation = '''# كلمات نفي لتحديث الحالة (ماخدتش، ما أخدتش، إلخ)
STATUS_NEGATION_WORDS = _norm_set({"مأخدتش", "ماخدتش", "ما أخدتش", "مااخدتش", "لم آخذ", "لم اخذ", "نسيت", "نسيان", "فوته", "فوتني", "skipped", "missed"})'''

new_negation = '''# كلمات نفي لتحديث الحالة (ماخدتش، ما أخدتش، إلخ)
STATUS_NEGATION_WORDS = _norm_set({"مأخدتش", "ماخدتش", "ماخدتهاش", "ما أخدتش", "مااخدتش", "لم آخذ", "لم اخذ", "نسيت", "نسيان", "فوته", "فوتني", "skipped", "missed"})'''

if old_negation in content:
    content = content.replace(old_negation, new_negation)
    print("Fixed STATUS_NEGATION_WORDS")
else:
    print("Could not find STATUS_NEGATION_WORDS")
    idx = content.find("STATUS_NEGATION_WORDS")
    if idx >= 0:
        print(f"Found at {idx}: {repr(content[idx:idx+200])}")

with open('scripts/route_command.py', 'w', encoding='utf-8') as f:
    f.write(content)
print("Done")