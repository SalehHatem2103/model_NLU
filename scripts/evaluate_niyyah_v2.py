#!/usr/bin/env python3
"""
SANAD NLU Models Evaluation on NIYYAH Dataset - Refined Version
===============================================================
Independent evaluation of frozen Kandil7 and MASSIVE models on the NIYYAH Arabic intent classification dataset.
Focus on intents that actually exist in NIYYAH and are relevant to SANAD (medical/healthcare).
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

# Get label mappings (keys are integers)
kandil_id2label = kandil_model.config.id2label
massive_id2label = massive_model.config.id2label

print(f"Kandil7 labels ({len(kandil_id2label)}): {list(kandil_id2label.values())}")
print(f"MASSIVE labels ({len(massive_id2label)}): {list(massive_id2label.values())}")

# Load NIYYAH dataset
print("\nLoading NIYYAH dataset...")
ds = load_dataset("niyyah/niyyah")

INTENT_COL = "النية"
TEXT_COL = "نص_الجملة"

# Get all unique NIYYAH intents from test set
test_data = ds["test"]
niyyah_intents_test = sorted(set(test_data[INTENT_COL]))
print(f"\nNIYYAH test intents ({len(niyyah_intents_test)}):")
for intent in niyyah_intents_test:
    count = sum(1 for x in test_data if x[INTENT_COL] == intent)
    print(f"  {intent}: {count}")

# ============================================================
# REFINED LABEL MAPPINGS: Only map NIYYAH intents that exist in test set
# ============================================================

# Kandil7 (Egyptian Arabic, 10 intents) - only map what exists in NIYYAH test
KANDIL7_MAP = {
    "إجراء اتصال": "call_contact",
    "الاستعلام عن الوقت": "read_time",
    "ضبط منبّه": "set_alarm",
    "فتح تطبيق": "open_app",
    "إرسال رسالة": "send_whatsapp",  # NIYYAH has "إرسال رسالة", Kandil7 has send_whatsapp/send_voice_message
    # "طوارئ" -> "emergency" - not in NIYYAH test set
    # "قراءة الرسائل" -> "read_contacts"/"read_missed_calls" - partial match
    # "جهاز تحكم" -> "device_control" - not in NIYYAH (NIYYAH has "التحكم بالصوت")
}

# MASSIVE (Arabic, 60 intents) - map only NIYYAH test intents that have reasonable matches
MASSIVE_MAP = {
    # Calendar (3 NIYYAH intents -> 3 MASSIVE intents)
    "إضافة موعد أو حدث للتقويم": "calendar_set",
    "استعراض التقويم": "calendar_query",
    "إلغاء منبّه": "calendar_remove",  # Note: NIYYAH "إلغاء منبّه" maps to alarm_remove in MASSIVE too

    # Time
    "الاستعلام عن الوقت": "datetime_query",
    "ضبط منبّه": "alarm_set",

    # Communication
    "إرسال بريد إلكتروني": "email_sendemail",
    "قراءة الرسائل": "email_query",
    "إرسال رسالة": "social_post",

    # Weather
    "الطقس": "weather_query",

    # Music/Media
    "تشغيل موسيقى/مقطع صوتي": "play_music",
    "إيقاف مؤقت للوسائط": "audio_volume_mute",
    "استئناف الوسائط": "play_music",

    # Navigation/Transport
    "الملاحة إلى وجهة": "transport_taxi",
    "الاستعلام عن الزحام/المرور": "transport_traffic",
    "البحث عن مطعم": "takeaway_query",

    # Search/Web
    "البحث في الويب": "qa_factoid",

    # Notes/Reminders
    "إنشاء ملاحظة": "lists_createoradd",
    "ضبط تذكير": "alarm_set",
    "ضبط مؤقّت": "alarm_set",

    # Social/Sharing
    "مشاركة محتوى": "social_post",

    # Device control
    "التحكم بالصوت": "audio_volume_up",
    "فتح تطبيق": None,  # MASSIVE doesn't have open_app
    "فتح الخريطة": None,  # MASSIVE doesn't have open_map

    # Not in MASSIVE or no good match
    "إجراء اتصال": None,
    "قراءة التنبيهات": None,
    "التقاط صورة": None,
    "تسجيل فيديو": None,
    "ترجمة نص": None,
    "الاستعلام عن البطارية": None,
    "خارج النطاق": None,
    "طوارئ": None,
}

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

    # Filter to only intents that have a mapping AND exist in test data
    test_intents = set(test_data[INTENT_COL])
    supported_intents = {k: v for k, v in intent_map.items() if v is not None and k in test_intents}
    print(f"NIYYAH intents supported by {model_name}: {len(supported_intents)}")
    for ni, ml in supported_intents.items():
        count = sum(1 for x in test_data if x[INTENT_COL] == ni)
        print(f"  {ni} ({count} samples) -> {ml}")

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
    labels = sorted(set(y_true))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0, labels=labels
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )

    # Per-class metrics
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
        "details": details,
        "mapping_used": supported_intents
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

def print_confusion_matrix(results, model_name):
    """Print confusion matrix in readable format."""
    cm_data = results["confusion_matrix"]
    labels = cm_data["labels"]
    matrix = cm_data["matrix"]

    print(f"\n{model_name} Confusion Matrix:")
    # Header
    print("     " + "  ".join(f"{l[:8]:>8}" for l in labels))
    for i, row in enumerate(matrix):
        print(f"{labels[i][:8]:>5} " + "  ".join(f"{v:>8}" for v in row))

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
        "| NIYYAH Intent | Model Label | Precision | Recall | F1 | Support |",
        "|---------------|-------------|-----------|--------|-----|---------|",
    ]

    # Need to reverse map for readable output
    kandil_rev_map = {v: k for k, v in kandil_results['mapping_used'].items()}
    for label in sorted(kandil_results['per_class'].keys()):
        pc = kandil_results['per_class'][label]
        niyyah_intent = kandil_rev_map.get(label, "N/A")
        report_lines.append(f"| {niyyah_intent} | {label} | {pc['precision']:.3f} | {pc['recall']:.3f} | {pc['f1']:.3f} | {pc['support']} |")

    report_lines.extend([
        "",
        "## MASSIVE Per-Class F1",
        "",
        "| NIYYAH Intent | Model Label | Precision | Recall | F1 | Support |",
        "|---------------|-------------|-----------|--------|-----|---------|",
    ])

    massive_rev_map = {v: k for k, v in massive_results['mapping_used'].items()}
    for label in sorted(massive_results['per_class'].keys()):
        pc = massive_results['per_class'][label]
        niyyah_intent = massive_rev_map.get(label, "N/A")
        report_lines.append(f"| {niyyah_intent} | {label} | {pc['precision']:.3f} | {pc['recall']:.3f} | {pc['f1']:.3f} | {pc['support']} |")

    # Shared intent comparison (NIYYAH intents both models support)
    kandil_niyyah = set(kandil_results['mapping_used'].keys())
    massive_niyyah = set(massive_results['mapping_used'].keys())
    shared_niyyah = kandil_niyyah & massive_niyyah

    if shared_niyyah:
        report_lines.extend([
            "",
            "## Shared NIYYAH Intent Comparison (both models support)",
            "",
            "| NIYYAH Intent | Kandil7 Label | MASSIVE Label | Kandil7 F1 | MASSIVE F1 | Better |",
            "|---------------|---------------|---------------|------------|------------|--------|",
        ])

        for niyyah_intent in sorted(shared_niyyah):
            k_label = kandil_results['mapping_used'][niyyah_intent]
            m_label = massive_results['mapping_used'][niyyah_intent]
            k_f1 = kandil_results['per_class'].get(k_label, {}).get('f1', 0)
            m_f1 = massive_results['per_class'].get(m_label, {}).get('f1', 0)
            better = "Kandil7" if k_f1 > m_f1 else "MASSIVE" if m_f1 > k_f1 else "Tie"
            report_lines.append(f"| {niyyah_intent} | {k_label} | {m_label} | {k_f1:.3f} | {m_f1:.3f} | {better} |")

    # Medical-relevant intents for SANAD
    medical_intents = [
        "إجراء اتصال",      # Call doctor/emergency
        "إضافة موعد أو حدث للتقويم",  # Book appointment
        "استعراض التقويم",  # View appointments
        "إلغاء منبّه",      # Cancel appointment/alarm
        "الاستعلام عن الوقت",  # Check time for meds
        "ضبط منبّه",        # Set medication reminder
        "إرسال رسالة",      # Send message to doctor/caregiver
        "الطقس",            # Weather (health-related)
    ]

    report_lines.extend([
        "",
        "## Medical-Relevant Intents for SANAD",
        "",
        "| NIYYAH Intent | Kandil7 F1 | MASSIVE F1 | Notes |",
        "|---------------|------------|------------|-------|",
    ])

    for intent in medical_intents:
        k_f1 = "N/A"
        m_f1 = "N/A"
        notes = []

        if intent in kandil_results['mapping_used']:
            k_label = kandil_results['mapping_used'][intent]
            k_f1 = f"{kandil_results['per_class'].get(k_label, {}).get('f1', 0):.3f}"
            notes.append(f"Kandil7:{k_label}")

        if intent in massive_results['mapping_used']:
            m_label = massive_results['mapping_used'][intent]
            m_f1 = f"{massive_results['per_class'].get(m_label, {}).get('f1', 0):.3f}"
            notes.append(f"MASSIVE:{m_label}")

        report_lines.append(f"| {intent} | {k_f1} | {m_f1} | {'; '.join(notes)} |")

    report_text = "\n".join(report_lines)
    report_file = output_dir / "niyyah_evaluation_report.md"
    report_file.write_text(report_text, encoding='utf-8')
    print(f"\nComparison report saved to {report_file}")

    # Also save as JSON for programmatic access
    comparison_json = {
        "summary": {
            "kandil7": {
                "samples": kandil_results['num_samples'],
                "accuracy": kandil_results['accuracy'],
                "macro_f1": kandil_results['macro_f1'],
                "weighted_f1": kandil_results['weighted_f1'],
                "classes": kandil_results['num_classes']
            },
            "massive": {
                "samples": massive_results['num_samples'],
                "accuracy": massive_results['accuracy'],
                "macro_f1": massive_results['macro_f1'],
                "weighted_f1": massive_results['weighted_f1'],
                "classes": massive_results['num_classes']
            }
        },
        "shared_intents": {intent: {
            "kandil7_f1": kandil_results['per_class'].get(kandil_results['mapping_used'][intent], {}).get('f1', 0),
            "massive_f1": massive_results['per_class'].get(massive_results['mapping_used'][intent], {}).get('f1', 0),
        } for intent in shared_niyyah},
        "medical_intents": {intent: {
            "kandil7_f1": kandil_results['per_class'].get(kandil_results['mapping_used'][intent], {}).get('f1', 0) if intent in kandil_results['mapping_used'] else None,
            "massive_f1": massive_results['per_class'].get(massive_results['mapping_used'][intent], {}).get('f1', 0) if intent in massive_results['mapping_used'] else None,
        } for intent in medical_intents}
    }

    comparison_file = output_dir / "niyyah_evaluation_comparison.json"
    with open(comparison_file, 'w', encoding='utf-8') as f:
        json.dump(comparison_json, f, ensure_ascii=False, indent=2)
    print(f"Comparison JSON saved to {comparison_file}")

def main():
    output_dir = Path("tests/niyyah_evaluation")
    test_data = ds["test"]

    print(f"NIYYAH test set size: {len(test_data)}")

    # Evaluate Kandil7
    kandil_results = evaluate_model(
        "kandil7",
        predict_kandil7,
        KANDIL7_MAP,
        test_data,
        output_dir
    )

    # Evaluate MASSIVE
    massive_results = evaluate_model(
        "massive",
        predict_massive,
        MASSIVE_MAP,
        test_data,
        output_dir
    )

    # Print confusion matrices
    if kandil_results:
        print_confusion_matrix(kandil_results, "Kandil7")
    if massive_results:
        print_confusion_matrix(massive_results, "MASSIVE")

    # Generate comparison report
    if kandil_results and massive_results:
        generate_comparison_report(kandil_results, massive_results, output_dir)

    print("\n✅ Evaluation complete!")

if __name__ == "__main__":
    main()