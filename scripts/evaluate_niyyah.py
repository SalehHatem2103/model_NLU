#!/usr/bin/env python3
"""
SANAD NLU Models Evaluation on NIYYAH Dataset
=============================================
Independent evaluation of frozen Kandil7 and MASSIVE models on the NIYYAH Arabic intent classification dataset.
No training or fine-tuning - just direct model inference.

Models:
- Kandil7: Egyptian Arabic, 10 intents, MARBERT (models/kandil7_marbert)
- MASSIVE: Arabic, 60 intents, MARBERTv2 (models/massive_marbert_e8)

NIYYAH Dataset: 30 intents, 3 splits (train=7352, val=1573, test=1575)
"""

import json
import torch
import numpy as np
from pathlib import Path
from collections import defaultdict
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
from safetensors.torch import load_file
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings("ignore")

# Model paths
ROOT = Path(__file__).parent.parent
KANDIL_PATH = str(ROOT / "models/kandil7_marbert")
MASSIVE_PATH = str(ROOT / "models/massive_marbert_e8")

# Load models manually (avoids from_pretrained issues)
print("Loading models...")
from safetensors.torch import load_file

kandil_tok = AutoTokenizer.from_pretrained(KANDIL_PATH)
kandil_config = AutoConfig.from_pretrained(KANDIL_PATH)
kandil_model = AutoModelForSequenceClassification.from_config(kandil_config)
kandil_model.load_state_dict(load_file(KANDIL_PATH + '/model.safetensors'))
kandil_model.eval()

massive_tok = AutoTokenizer.from_pretrained(MASSIVE_PATH)
massive_config = AutoConfig.from_pretrained(MASSIVE_PATH)
massive_model = AutoModelForSequenceClassification.from_config(massive_config)
massive_model.load_state_dict(load_file(MASSIVE_PATH + '/model.safetensors'))
massive_model.eval()

# Get label mappings
kandil_id2label = kandil_model.config.id2label
massive_id2label = massive_model.config.id2label

print(f"Kandil7 labels ({len(kandil_id2label)}): {list(kandil_id2label.values())}")
print(f"MASSIVE labels ({len(massive_id2label)}): {list(massive_id2label.values())}")

# Load NIYYAH dataset
print("\nLoading NIYYAH dataset...")
ds = load_dataset("niyyah/niyyah")

# Column names in NIYYAH (Arabic)
INTENT_COL = "النية"
TEXT_COL = "نص_الجملة"

# Get all unique NIYYAH intents
niyyah_intents = set()
for split in ds:
    niyyah_intents.update(ds[split][INTENT_COL])
niyyah_intents = sorted(list(niyyah_intents))
print(f"\nNIYYAH intents ({len(niyyah_intents)}):")
for i, intent in enumerate(niyyah_intents):
    print(f"  {i}: {intent}")

# ============================================================
# LABEL MAPPINGS: NIYYAH intent -> Model label (or None if not supported)
# ============================================================

# Kandil7 mapping (Egyptian Arabic, 10 intents)
# Only map intents that Kandil7 actually supports
KANDIL7_NIYYAH_MAP = {
    "إجراء اتصال": "call_contact",
    "قراءة الرسائل": None,  # read_contacts/read_missed_calls - partial
    "الاستعلام عن الوقت": "read_time",
    "ضبط منبّه": "set_alarm",
    "إلغاء منبّه": None,  # No direct alarm_remove in Kandil7
    "فتح تطبيق": "open_app",
    "جهاز تحكم": "device_control",
    "طوارئ": "emergency",
    "إرسال رسالة": "send_whatsapp",  # maps to send_whatsapp or send_voice_message
    "إرسال بريد إلكتروني": None,
    # Unsupported by Kandil7 (no calendar, weather, music, IoT, etc.)
    "إضافة موعد أو حدث للتقويم": None,
    "استعراض التقويم": None,
    "إلغاء منبّه": None,
    "البحث عن مطعم": None,
    "الاستعلام عن الزحام/المرور": None,
    "الملاحة إلى وجهة": None,
    "فتح الخريطة": None,
    "الطقس": None,
    "تشغيل موسيقى/مقطع صوتي": None,
    "إيقاف مؤقت للوسائط": None,
    "استئناف الوسائط": None,
    "البحث في الويب": None,
    "ترجمة نص": None,
    "التحكم بالصوت": None,
    "التقاط صورة": None,
    "تسجيل فيديو": None,
    "مشاركة محتوى": None,
    "إنشاء ملاحظة": None,
    "ضبط تذكير": None,
    "ضبط مؤقّت": None,
    "الاستعلام عن البطارية": None,
    "خارج النطاق": None,  # Not a real intent, but NIYYAH has it
}

# MASSIVE mapping (Arabic, 60 intents)
MASSIVE_NIYYAH_MAP = {
    # Calendar (3 intents - directly supported)
    "إضافة موعد أو حدث للتقويم": "calendar_set",
    "استعراض التقويم": "calendar_query",
    "إلغاء منبّه": "calendar_remove",  # closest match

    # Time/Datetime
    "الاستعلام عن الوقت": "datetime_query",
    "ضبط منبّه": "alarm_set",
    "إلغاء منبّه": "alarm_remove",
    "الاستعلام عن البطارية": None,

    # Communication
    "إجراء اتصال": None,  # No direct call_contact in MASSIVE
    "إرسال رسالة": "social_post",  # closest
    "إرسال بريد إلكتروني": "email_sendemail",
    "قراءة الرسائل": "email_query",
    "قراءة التنبيهات": None,

    # Apps/Device
    "فتح تطبيق": None,
    "فتح الخريطة": None,
    "التحكم بالصوت": "audio_volume_up",  # partial - volume control
    "جهاز تحكم": "iot_hue_lighton",  # partial - IoT control

    # Weather
    "الطقس": "weather_query",

    # Music/Media
    "تشغيل موسيقى/مقطع صوتي": "play_music",
    "إيقاف مؤقت للوسائط": "audio_volume_mute",  # closest
    "استئناف الوسائط": "play_music",  # closest

    # Navigation/Transport
    "الملاحة إلى وجهة": "transport_taxi",
    "الاستعلام عن الزحام/المرور": "transport_traffic",
    "البحث عن مطعم": "takeaway_query",

    # Search/Web
    "البحث في الويب": "qa_factoid",
    "ترجمة نص": None,

    # Media capture
    "التقاط صورة": None,
    "تسجيل فيديو": None,

    # Notes/Reminders
    "إنشاء ملاحظة": "lists_createoradd",
    "ضبط تذكير": "alarm_set",  # closest
    "ضبط مؤقّت": "alarm_set",  # closest

    # Social/Sharing
    "مشاركة محتوى": "social_post",

    # Emergency
    "طوارئ": None,  # No emergency intent in MASSIVE

    # Out of scope
    "خارج النطاق": None,

    # General
    "general_greet": "general_greet",
    "general_joke": "general_joke",
    "general_quirky": "general_quirky",
    "social_query": "social_query",
    "news_query": "news_query",
    "recommendation_events": "recommendation_events",
    "recommendation_locations": "recommendation_locations",
    "recommendation_movies": "recommendation_movies",
    "cooking_recipe": "cooking_recipe",
    "cooking_query": "cooking_query",
    "play_audiobook": "play_audiobook",
    "play_podcasts": "play_podcasts",
    "play_radio": "play_radio",
    "play_game": "play_game",
    "music_query": "music_query",
    "music_likeness": "music_likeness",
    "music_dislikeness": "music_dislikeness",
    "music_settings": "music_settings",
    "email_query": "email_query",
    "email_querycontact": "email_querycontact",
    "email_addcontact": "email_addcontact",
    "datetime_convert": "datetime_convert",
    "datetime_query": "datetime_query",
    "qa_currency": "qa_currency",
    "qa_definition": "qa_definition",
    "qa_factoid": "qa_factoid",
    "qa_maths": "qa_maths",
    "qa_stock": "qa_stock",
    "transport_query": "transport_query",
    "transport_ticket": "transport_ticket",
    "transport_taxi": "transport_taxi",
    "transport_traffic": "transport_traffic",
    "takeaway_query": "takeaway_query",
    "takeaway_order": "takeaway_order",
    "alarm_query": "alarm_query",
    "alarm_set": "alarm_set",
    "alarm_remove": "alarm_remove",
    "lists_createoradd": "lists_createoradd",
    "lists_query": "lists_query",
    "lists_remove": "lists_remove",
    "audio_volume_up": "audio_volume_up",
    "audio_volume_down": "audio_volume_down",
    "audio_volume_mute": "audio_volume_mute",
    "audio_volume_other": "audio_volume_other",
    "iot_hue_lighton": "iot_hue_lighton",
    "iot_hue_lightoff": "iot_hue_lightoff",
    "iot_hue_lightup": "iot_hue_lightup",
    "iot_hue_lightdim": "iot_hue_lightdim",
    "iot_hue_lightchange": "iot_hue_lightchange",
    "iot_wemo_on": "iot_wemo_on",
    "iot_wemo_off": "iot_wemo_off",
    "iot_cleaning": "iot_cleaning",
    "iot_coffee": "iot_coffee",
    "weather_query": "weather_query",
}

# For evaluation, we'll create a "supported" mapping where NIYYAH intents map to model labels
# We evaluate on the TEST split only

def predict_kandil7(text, max_len=32):
    """Run inference on Kandil7 model."""
    enc = kandil_tok([text], truncation=True, max_length=max_len, return_tensors="pt")
    with torch.no_grad():
        logits = kandil_model(**enc).logits
        probs = logits.softmax(-1)[0]
    pred_id = int(probs.argmax())
    pred_label = kandil_id2label[pred_id]
    conf = float(probs[pred_id])
    return pred_label, conf

def predict_massive(text, max_len=48):
    """Run inference on MASSIVE model."""
    enc = massive_tok([text], truncation=True, max_length=max_len, return_tensors="pt")
    with torch.no_grad():
        logits = massive_model(**enc).logits
        probs = logits.softmax(-1)[0]
    pred_id = int(probs.argmax())
    pred_label = massive_id2label[pred_id]
    conf = float(probs[pred_id])
    return pred_label, conf

def evaluate_model(model_name, predict_fn, intent_map, test_data, output_dir):
    """Evaluate a model on NIYYAH test set with given intent mapping."""
    print(f"\n{'='*60}")
    print(f"Evaluating {model_name} on NIYYAH test set")
    print(f"{'='*60}")

    # Filter test data to only intents that have a mapping
    supported_intents = {k: v for k, v in intent_map.items() if v is not None}
    print(f"NIYYAH intents supported by {model_name}: {len(supported_intents)}")
    for ni, ml in supported_intents.items():
        print(f"  {ni} -> {ml}")

    # Collect predictions
    y_true = []
    y_pred = []
    y_conf = []
    details = []

    for i, sample in enumerate(test_data):
        niyyah_intent = sample[INTENT_COL]
        text = sample[TEXT_COL]

        if niyyah_intent not in supported_intents:
            continue

        expected_model_label = supported_intents[niyyah_intent]
        pred_label, conf = predict_fn(text)

        y_true.append(expected_model_label)
        y_pred.append(pred_label)
        y_conf.append(conf)
        details.append({
            "index": i,
            "text": text,
            "niyyah_intent": niyyah_intent,
            "expected_model_label": expected_model_label,
            "predicted_model_label": pred_label,
            "confidence": conf,
            "correct": expected_model_label == pred_label
        })

    if not y_true:
        print(f"No supported intents in test set for {model_name}")
        return None

    # Compute metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0, labels=sorted(set(y_true))
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )

    # Per-class metrics
    labels = sorted(set(y_true))
    per_class = {}
    for i, label in enumerate(labels):
        per_class[label] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i])
        }

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Results
    results = {
        "model": model_name,
        "dataset": "niyyah_test",
        "num_samples": len(y_true),
        "num_classes": len(labels),
        "accuracy": float(accuracy),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": labels,
            "matrix": cm.tolist()
        },
        "details": details
    }

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / f"{model_name}_niyyah_evaluation.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Results saved to {results_file}")

    # Print summary
    print(f"\n{model_name} Results:")
    print(f"  Samples evaluated: {len(y_true)}")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Macro F1: {macro_f1:.4f}")
    print(f"  Weighted F1: {weighted_f1:.4f}")
    print(f"  Classes: {len(labels)}")

    # Per-class breakdown
    print(f"\nPer-class F1:")
    for label in labels:
        pc = per_class[label]
        print(f"  {label}: P={pc['precision']:.3f} R={pc['recall']:.3f} F1={pc['f1']:.3f} (n={pc['support']})")

    return results

def main():
    output_dir = Path("tests/niyyah_evaluation")
    test_data = ds["test"]

    print(f"NIYYAH test set size: {len(test_data)}")

    # Evaluate Kandil7
    kandil_results = evaluate_model(
        "kandil7",
        predict_kandil7,
        KANDIL7_NIYYAH_MAP,
        test_data,
        output_dir
    )

    # Evaluate MASSIVE
    massive_results = evaluate_model(
        "massive",
        predict_massive,
        MASSIVE_NIYYAH_MAP,
        test_data,
        output_dir
    )

    # Generate comparison report
    if kandil_results and massive_results:
        generate_comparison_report(kandil_results, massive_results, output_dir)

    print("\n✅ Evaluation complete!")

def generate_comparison_report(kandil_results, massive_results, output_dir):
    """Generate a comparison report between the two models."""
    report_lines = [
        "# SANAD NLU Models Evaluation on NIYYAH Dataset",
        "",
        "## Summary",
        "",
        "| Model | Samples | Accuracy | Macro F1 | Weighted F1 | Classes Supported |",
        "|-------|---------|----------|----------|-------------|-------------------|",
        f"| Kandil7 | {kandil_results['num_samples']} | {kandil_results['accuracy']:.4f} | {kandil_results['macro_f1']:.4f} | {kandil_results['weighted_f1']:.4f} | {kandil_results['num_classes']} |",
        f"| MASSIVE | {massive_results['num_samples']} | {massive_results['accuracy']:.4f} | {massive_results['macro_f1']:.4f} | {massive_results['weighted_f1']:.4f} | {massive_results['num_classes']} |",
        "",
        "## Kandil7 Per-Class F1",
        "",
        "| Intent | Precision | Recall | F1 | Support |",
        "|--------|-----------|--------|-----|---------|",
    ]

    for label in sorted(kandil_results['per_class'].keys()):
        pc = kandil_results['per_class'][label]
        report_lines.append(f"| {label} | {pc['precision']:.3f} | {pc['recall']:.3f} | {pc['f1']:.3f} | {pc['support']} |")

    report_lines.extend([
        "",
        "## MASSIVE Per-Class F1",
        "",
        "| Intent | Precision | Recall | F1 | Support |",
        "|--------|-----------|--------|-----|---------|",
    ])

    for label in sorted(massive_results['per_class'].keys()):
        pc = massive_results['per_class'][label]
        report_lines.append(f"| {label} | {pc['precision']:.3f} | {pc['recall']:.3f} | {pc['f1']:.3f} | {pc['support']} |")

    # Shared intent comparison
    kandil_labels = set(kandil_results['per_class'].keys())
    massive_labels = set(massive_results['per_class'].keys())
    shared = kandil_labels & massive_labels

    if shared:
        report_lines.extend([
            "",
            "## Shared Intent Comparison (both models support)",
            "",
            "| Intent | Kandil7 F1 | MASSIVE F1 | Better |",
            "|--------|------------|------------|--------|",
        ])

        for label in sorted(shared):
            k_f1 = kandil_results['per_class'][label]['f1']
            m_f1 = massive_results['per_class'][label]['f1']
            better = "Kandil7" if k_f1 > m_f1 else "MASSIVE" if m_f1 > k_f1 else "Tie"
            report_lines.append(f"| {label} | {k_f1:.3f} | {m_f1:.3f} | {better} |")

    report_text = "\n".join(report_lines)
    report_file = output_dir / "niyyah_evaluation_report.md"
    report_file.write_text(report_text, encoding='utf-8')
    print(f"\nComparison report saved to {report_file}")

if __name__ == "__main__":
    main()