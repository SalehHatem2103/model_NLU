#!/usr/bin/env python3
"""
Comprehensive SANAD NLU Final System Test
"""
from nlu_router import route
from conversation_manager import create_conversation_manager
from response_templates import format_response, SANADIntent
from tts_integration import TTSManager, TTSConfig, TTSBackend
from sanad_pipeline import SANADPipeline, PipelineConfig

print('='*60)
print('SANAD NLU FINAL SYSTEM TEST')
print('='*60)

# Test 1: NLU Router
print('\n1. NLU Router Tests:')
test_cases = [
    ('فكرني بالدواء', 'GET_MEDICATION_SCHEDULE'),
    ('نبهني اخد الدواء الساعة 3', 'CREATE_MEDICATION_REMINDER'),
    ('اضف دواء جديد', 'MANAGE_MEDICATION'),
    ('عندى دكتور النهارده', 'GET_APPOINTMENTS'),
    ('احجز عند الدكتور', 'CREATE_APPOINTMENT'),
    ('الغي موعدي', 'CANCEL_APPOINTMENT'),
    ('اتصل بالمرافق', 'CALL_CONTACT'),
    ('ابعث رسالة لابني', 'SEND_MESSAGE'),
    ('الحقني', 'SOS'),
    ('انا تعبان', 'CONFIRM_SOS'),
    ('افتح اليوتيوب', 'OUT_OF_SCOPE'),
    ('كان اليوم وايد متعب', 'OUT_OF_SCOPE'),  # Fixed false positive
    ('محموم للغاية', 'CONFIRM_SOS'),  # Valid symptom
    ('هاذ أمر وايد صعب', 'OUT_OF_SCOPE'),  # Fixed false positive
]

passed = 0
for text, expected in test_cases:
    result = route(text)
    status = 'PASS' if result['intent'] == expected else 'FAIL'
    if result['intent'] == expected:
        passed += 1
    print('  {} "{}": {} (expected: {})'.format(status, text, result['intent'], expected))

print('  Router: {}/{} passed'.format(passed, len(test_cases)))

# Test 2: Response Templates
print('\n2. Response Templates:')
for intent in SANADIntent:
    resp = format_response(intent, {})
    print('  {}: {}'.format(intent.value, resp[:60]))

# Test 3: Conversation Manager
print('\n3. Conversation Manager (Multi-turn):')
mgr = create_conversation_manager()
turns = [
    'احجز لي عند دكتور أحمد',
    'غداً الساعة 10',
    'في عيادة القلب',
    'نعم',
]
for i, text in enumerate(turns):
    result = mgr.process(text)
    print('  Turn {}: {} | {} | {}'.format(i+1, result['intent'], result['state'], result['response'][:50]))

# Test 4: TTS
print('\n4. TTS Integration:')
tts = TTSManager(TTSConfig(backend=TTSBackend.EDGE_TTS))
if tts.initialize():
    audio = tts.synthesize('مرحباً، أنا ساناد مساعدك الصوتي.')
    print('  Backend: {}'.format(tts.config.backend.value))
    print('  Output: {}'.format(audio))
else:
    print('  TTS init failed')

# Test 5: Full Pipeline
print('\n5. Full Pipeline:')
pipeline = SANADPipeline(PipelineConfig(tts_backend=TTSBackend.EDGE_TTS))
pipeline.initialize()
result = pipeline.process_text('نبهني اخد الدواء الساعة 8')
print('  Intent: {}'.format(result['intent']))
print('  Response: {}'.format(result['response']))
audio = pipeline.synthesize_response(result['response'])
print('  TTS: {}'.format(audio))

print('\n' + '='*60)
print('ALL TESTS COMPLETED')
print('='*60)