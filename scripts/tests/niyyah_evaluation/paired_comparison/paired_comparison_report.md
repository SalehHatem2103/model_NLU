# SANAD NLU Models - Fair Paired Evaluation on NIYYAH Dataset

Evaluated Kandil7 and MASSIVE on **158 identical samples** across **3 shared intents** where both models have valid label mappings.

## Shared Intents & Canonical Labels

| NIYYAH Intent | Canonical | Kandil7 Label | MASSIVE Label | Samples |
|---------------|-----------|---------------|---------------|---------|
| إرسال رسالة | SEND_MESSAGE | send_whatsapp | social_post | 52 |
| الاستعلام عن الوقت | QUERY_TIME | read_time | datetime_query | 53 |
| ضبط منبّه | SET_ALARM | set_alarm | alarm_set | 53 |

## Excluded Intents (No Valid Mapping in Both Models)

| NIYYAH Intent | Reason |
|---------------|--------|
| إجراء اتصال | Only Kandil7 has call_contact; MASSIVE has no equivalent |
| فتح تطبيق | Only Kandil7 has open_app; MASSIVE has no equivalent |
| إضافة موعد أو حدث للتقويم | Only MASSIVE has calendar_set; Kandil7 has no calendar intents |
| استعراض التقويم | Only MASSIVE has calendar_query; Kandil7 has no calendar intents |
| إلغاء منبّه | Only MASSIVE has calendar_remove/alarm_remove; Kandil7 has no equivalent |
| إرسال بريد إلكتروني | Only MASSIVE has email_sendemail; Kandil7 has no equivalent |
| قراءة الرسائل | Only MASSIVE has email_query; Kandil7 has read_contacts/read_missed_calls (different semantics) |
| الطقس | Only MASSIVE has weather_query; Kandil7 has no equivalent |
| تشغيل موسيقى/مقطع صوتي | Only MASSIVE has play_music; Kandil7 has no equivalent |
| إيقاف مؤقت للوسائط | Only MASSIVE has audio_volume_mute; Kandil7 has no equivalent |
| استئناف الوسائط | Only MASSIVE has play_music (resume); Kandil7 has no equivalent |
| الملاحة إلى وجهة | Only MASSIVE has transport_taxi; Kandil7 has no equivalent |
| الاستعلام عن الزحام/المرور | Only MASSIVE has transport_traffic; Kandil7 has no equivalent |
| البحث عن مطعم | Only MASSIVE has takeaway_query; Kandil7 has no equivalent |
| البحث في الويب | Only MASSIVE has qa_factoid; Kandil7 has no equivalent |
| إنشاء ملاحظة | Only MASSIVE has lists_createoradd; Kandil7 has no equivalent |
| ضبط تذكير | Only MASSIVE has alarm_set; Kandil7 has set_alarm (already covered by ضبط منبّه) |
| ضبط مؤقّت | Only MASSIVE has alarm_set; Kandil7 has set_alarm (already covered by ضبط منبّه) |
| مشاركة محتوى | Only MASSIVE has social_post; Kandil7 has send_whatsapp (already covered by إرسال رسالة) |
| التحكم بالصوت | Only MASSIVE has audio_volume_up; Kandil7 has no equivalent |
| قراءة التنبيهات | No equivalent in either model |
| الاستعلام عن البطارية | No equivalent in either model |
| التقاط صورة | No equivalent in either model |
| تسجيل فيديو | No equivalent in either model |
| ترجمة نص | No equivalent in either model |
| فتح الخريطة | No equivalent in either model |
| خارج النطاق | Not a real intent; NIYYAH meta-label |

## Paired Metrics Comparison

| Metric | Kandil7 | MASSIVE | Difference (K - M) |
|--------|---------|---------|-------------------|
| Accuracy | 0.7278 | 0.2911 | +0.4367 |
| Macro Precision | 0.9303 | 1.0000 | -0.0697 |
| Macro Recall | 0.7254 | 0.2902 | +0.4353 |
| **Macro F1** | **0.7683** | **0.4079** | **+0.3604** |
| Weighted Precision | 0.9299 | 1.0000 | -0.0701 |
| Weighted Recall | 0.7278 | 0.2911 | +0.4367 |
| Weighted F1 | 0.7699 | 0.4089 | +0.3610 |

## Per-Intent F1 Scores

| Canonical Intent | Kandil7 F1 | MASSIVE F1 | Better Model |
|------------------|------------|------------|--------------|
| SEND_MESSAGE | 0.5143 | 0.2373 | Kandil7 |
| QUERY_TIME | 0.9072 | 0.2333 | Kandil7 |
| SET_ALARM | 0.8833 | 0.7529 | Kandil7 |

## Out-of-Shared Predictions

- Kandil7 predictions outside shared label set: 29
- MASSIVE predictions outside shared label set: 112

## Paired Error Analysis

| Category | Count | Percentage |
|----------|-------|------------|
| BOTH_CORRECT | 40 | 25.3% |
| BOTH_INCORRECT | 37 | 23.4% |
| KANDIL7_ONLY | 75 | 47.5% |
| MASSIVE_ONLY | 6 | 3.8% |

## Statistical Comparison (McNemar's Test)

- **Contingency Table**: [[40, 75], [6, 37]]
- **Test Statistic**: 57.0864
- **p-value**: 0.0000
- **Method**: exact binomial
- **Result**: **Yes**, the difference is statistically significant (p < 0.05).

## Bootstrap Confidence Intervals (95%)

- Kandil7 Accuracy CI: [0.6582, 0.7911]
- MASSIVE Accuracy CI: [0.2215, 0.3608]
- Kandil7 Macro-F1 CI: [0.7015, 0.8217]
- MASSIVE Macro-F1 CI: [0.3318, 0.4781]

## Comparison with Original (Unequal) Evaluation

| Evaluation | Model | Samples | Accuracy | Macro F1 | Weighted F1 |
|------------|-------|---------|----------|----------|-------------|
| Original | Kandil7 | 263 | 0.6274 | 0.3304 | 0.6621 |
| Original | MASSIVE | 1103 | 0.3735 | 0.1399 | 0.4056 |
| **Paired** | **Kandil7** | **158** | **0.7278** | **0.7683** | **0.7699** |
| **Paired** | **MASSIVE** | **158** | **0.2911** | **0.4079** | **0.4089** |

**Key Insight**: Original evaluation compared different sample sets (263 vs 1,103 samples, different intents). Paired evaluation enables valid head-to-head comparison.

## Final Conclusions

### 1. Which model performs better on the exact same samples?
Kandil7 has higher accuracy (72.8% vs 29.1%) and higher macro-F1 (0.768 vs 0.408).

### 2. Which model has better Macro-F1?
Kandil7: 0.768 vs MASSIVE: 0.408. Kandil7 leads by 0.360 points.

### 3. Which shared intents are handled better by each model?
- **SEND_MESSAGE**: Kandil7 (0.514) > MASSIVE (0.237)
- **QUERY_TIME**: Kandil7 (0.907) > MASSIVE (0.233)
- **SET_ALARM**: Kandil7 (0.883) > MASSIVE (0.753)

### 4. Is the observed performance difference statistically significant?
McNemar's test p-value: 0.0000. **Yes**, the difference is statistically significant (p < 0.05).

### 5. What can we legitimately conclude about the two models?
- On the 3 shared intents (SEND_MESSAGE, QUERY_TIME, SET_ALARM), Kandil7 outperforms MASSIVE on all three.
- This reflects Kandil7's Egyptian Arabic training (NIYYAH includes Egyptian/Gulf dialects) vs MASSIVE's MSA focus.
- MASSIVE has broader intent coverage (calendar, weather, music, etc.) but those intents have no Kandil7 equivalent.
- The paired evaluation is limited to only 3 intents / 158 samples — not representative of full SANAD scope.

### 6. Does this evaluation provide evidence about the SANAD Router effectiveness?
**No.** This evaluates FROZEN base models in isolation, bypassing the complete SANAD Router.
The Router adds: rule-based preprocessing, SOS gate, candidate expansion, veto logic, confidence thresholds,
and cascading model selection — none of which are tested here.
Router-level evaluation requires the full pipeline (eval_router.py, test_nlu.py).

## Files Generated

- `shared_evaluation_dataset.csv` — 158 samples with ground truth
- `shared_label_mapping.csv` — Canonical mapping with inclusion/exclusion reasons
- `paired_predictions.csv` — Sample-level predictions for both models
- `paired_metrics.json` — Complete metrics for both models
- `kandil7_classification_report.csv` — sklearn classification report
- `massive_classification_report.csv` — sklearn classification report
- `kandil7_confusion_matrix.png` / `massive_confusion_matrix.png` — Visual confusion matrices
- `paired_error_analysis.md` — Detailed error categorization
- `statistical_comparison.json` — McNemar test + bootstrap CIs
- `original_comparison.json` — Comparison with original unequal evaluation
- `paired_comparison_report.md` — This report