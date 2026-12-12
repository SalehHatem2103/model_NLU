# SANAD NLU Models Evaluation on NIYYAH Dataset

## Summary

| Model | Samples | Accuracy | Macro F1 | Weighted F1 | Classes Supported |
|-------|---------|----------|----------|-------------|-------------------|
| Kandil7 | 263 | 0.6274 | 0.3304 | 0.6621 | 5 |
| MASSIVE | 1103 | 0.3735 | 0.1399 | 0.4056 | 17 |

## Kandil7 Per-Class F1

| NIYYAH Intent | Model Label | Precision | Recall | F1 | Support |
|---------------|-------------|-----------|--------|-----|---------|
| إجراء اتصال | call_contact | 0.786 | 0.623 | 0.695 | 53 |
| فتح تطبيق | open_app | 1.000 | 0.327 | 0.493 | 52 |
| الاستعلام عن الوقت | read_time | 0.830 | 0.830 | 0.830 | 53 |
| إرسال رسالة | send_whatsapp | 0.947 | 0.346 | 0.507 | 52 |
| ضبط منبّه | set_alarm | 0.639 | 1.000 | 0.779 | 53 |

## MASSIVE Per-Class F1

| NIYYAH Intent | Model Label | Precision | Recall | F1 | Support |
|---------------|-------------|-----------|--------|-----|---------|
| ضبط مؤقّت | alarm_set | 0.868 | 0.209 | 0.337 | 158 |
| إيقاف مؤقت للوسائط | audio_volume_mute | 0.857 | 0.226 | 0.358 | 53 |
| التحكم بالصوت | audio_volume_up | 1.000 | 0.604 | 0.753 | 53 |
| استعراض التقويم | calendar_query | 0.409 | 0.849 | 0.552 | 53 |
| إلغاء منبّه | calendar_remove | 0.000 | 0.000 | 0.000 | 53 |
| إضافة موعد أو حدث للتقويم | calendar_set | 0.212 | 0.660 | 0.321 | 53 |
| الاستعلام عن الوقت | datetime_query | 1.000 | 0.132 | 0.233 | 53 |
| قراءة الرسائل | email_query | 0.905 | 0.731 | 0.809 | 52 |
| إرسال بريد إلكتروني | email_sendemail | 0.510 | 0.962 | 0.667 | 52 |
| إنشاء ملاحظة | lists_createoradd | 0.571 | 0.078 | 0.138 | 51 |
| استئناف الوسائط | play_music | 0.839 | 0.495 | 0.623 | 105 |
| البحث في الويب | qa_factoid | 0.000 | 0.000 | 0.000 | 52 |
| مشاركة محتوى | social_post | 0.862 | 0.240 | 0.376 | 104 |
| البحث عن مطعم | takeaway_query | 0.000 | 0.000 | 0.000 | 53 |
| الملاحة إلى وجهة | transport_taxi | 1.000 | 0.057 | 0.107 | 53 |
| الاستعلام عن الزحام/المرور | transport_traffic | 0.818 | 0.509 | 0.628 | 53 |
| الطقس | weather_query | 0.961 | 0.942 | 0.951 | 52 |

## Shared NIYYAH Intent Comparison (both models support)

| NIYYAH Intent | Kandil7 Label | MASSIVE Label | Kandil7 F1 | MASSIVE F1 | Better |
|---------------|---------------|---------------|------------|------------|--------|
| إرسال رسالة | send_whatsapp | social_post | 0.507 | 0.376 | Kandil7 |
| الاستعلام عن الوقت | read_time | datetime_query | 0.830 | 0.233 | Kandil7 |
| ضبط منبّه | set_alarm | alarm_set | 0.779 | 0.337 | Kandil7 |

## Medical-Relevant Intents for SANAD

| NIYYAH Intent | Kandil7 F1 | MASSIVE F1 | Notes |
|---------------|------------|------------|-------|
| إجراء اتصال | 0.695 | N/A | Kandil7:call_contact |
| إضافة موعد أو حدث للتقويم | N/A | 0.321 | MASSIVE:calendar_set |
| استعراض التقويم | N/A | 0.552 | MASSIVE:calendar_query |
| إلغاء منبّه | N/A | 0.000 | MASSIVE:calendar_remove |
| الاستعلام عن الوقت | 0.830 | 0.233 | Kandil7:read_time; MASSIVE:datetime_query |
| ضبط منبّه | 0.779 | 0.337 | Kandil7:set_alarm; MASSIVE:alarm_set |
| إرسال رسالة | 0.507 | 0.376 | Kandil7:send_whatsapp; MASSIVE:social_post |
| الطقس | N/A | 0.951 | MASSIVE:weather_query |