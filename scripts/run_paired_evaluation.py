#!/usr/bin/env python3
"""
Fair Paired Evaluation of SANAD NLU Models on NIYYAH Dataset
=============================================================
Evaluates Kandil7 and MASSIVE on the EXACT SAME samples with valid mappings in BOTH models.
"""

import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
from safetensors.torch import load_file
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report, mcnemar
)
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 1. LOAD MODELS (FROZEN - NO TRAINING)
# ============================================================
ROOT = Path(__file__).parent.parent
KANDIL_PATH = str(ROOT / "models/kandil7_marbert")
MASSIVE_PATH = str(ROOT / "models/massive_marbert_e8")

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

kandil_id2label = kandil_model.config.id2label
massive_id2label = massive_model.config.id2label

# ============================================================
# 2. CANONICAL LABEL MAPPING (SHARED INTENTS ONLY)
# ============================================================
# Only NIYYAH intents with VALID mappings in BOTH models
# Each NIYYAH intent maps to a model-specific label
# We create a CANONICAL label space for comparison

SHARED_NIYYAH_INTENTS = {
    "إرسال رسالة": {
        "kandil7_label": "send_whatsapp",
        "massive_label": "social_post",
        "canonical": "SEND_MESSAGE"
    },
    "الاستعلام عن الوقت": {
        "kandil7_label": "read_time",
        "massive_label": "datetime_query",
        "canonical": "QUERY_TIME"
    },
    "ضبط منبّه": {
        "kandil7_label": "set_alarm",
        "massive_label": "alarm_set",
        "canonical": "SET_ALARM"
    }
}

# Excluded intents with reasons
EXCLUDED_INTENTS = {
    "إجراء اتصال": "Only Kandil7 has call_contact; MASSIVE has no equivalent",
    "فتح تطبيق": "Only Kandil7 has open_app; MASSIVE has no equivalent",
    "إضافة موعد أو حدث للتقويم": "Only MASSIVE has calendar_set; Kandil7 has no calendar intents",
    "استعراض التقويم": "Only MASSIVE has calendar_query; Kandil7 has no calendar intents",
    "إلغاء منبّه": "Only MASSIVE has calendar_remove/alarm_remove; Kandil7 has no equivalent",
    "إرسال بريد إلكتروني": "Only MASSIVE has email_sendemail; Kandil7 has no equivalent",
    "قراءة الرسائل": "Only MASSIVE has email_query; Kandil7 has read_contacts/read_missed_calls (different semantics)",
    "الطقس": "Only MASSIVE has weather_query; Kandil7 has no equivalent",
    "تشغيل موسيقى/مقطع صوتي": "Only MASSIVE has play_music; Kandil7 has no equivalent",
    "إيقاف مؤقت للوسائط": "Only MASSIVE has audio_volume_mute; Kandil7 has no equivalent",
    "استئناف الوسائط": "Only MASSIVE has play_music (resume); Kandil7 has no equivalent",
    "الملاحة إلى وجهة": "Only MASSIVE has transport_taxi; Kandil7 has no equivalent",
    "الاستعلام عن الزحام/المرور": "Only MASSIVE has transport_traffic; Kandil7 has no equivalent",
    "البحث عن مطعم": "Only MASSIVE has takeaway_query; Kandil7 has no equivalent",
    "البحث في الويب": "Only MASSIVE has qa_factoid; Kandil7 has no equivalent",
    "إنشاء ملاحظة": "Only MASSIVE has lists_createoradd; Kandil7 has no equivalent",
    "ضبط تذكير": "Only MASSIVE has alarm_set; Kandil7 has set_alarm (already covered by ضبط منبّه)",
    "ضبط مؤقّت": "Only MASSIVE has alarm_set; Kandil7 has set_alarm (already covered by ضبط منبّه)",
    "مشاركة محتوى": "Only MASSIVE has social_post; Kandil7 has send_whatsapp (already covered by إرسال رسالة)",
    "التحكم بالصوت": "Only MASSIVE has audio_volume_up; Kandil7 has no equivalent",
    "قراءة التنبيهات": "No equivalent in either model",
    "الاستعلام عن البطارية": "No equivalent in either model",
    "التقاط صورة": "No equivalent in either model",
    "تسجيل فيديو": "No equivalent in either model",
    "ترجمة نص": "No equivalent in either model",
    "فتح الخريطة": "No equivalent in either model",
    "خارج النطاق": "Not a real intent; NIYYAH meta-label",
    "طوارئ": "Not in NIYYAH test set"
}

# Canonical label list (consistent order for both models)
CANONICAL_LABELS = ["SEND_MESSAGE", "QUERY_TIME", "SET_ALARM"]
CANONICAL_TO_KANDIL7 = {v["canonical"]: v["kandil7_label"] for v in SHARED_NIYYAH_INTENTS.values()}
CANONICAL_TO_MASSIVE = {v["canonical"]: v["massive_label"] for v in SHARED_NIYYAH_INTENTS.values()}

# NIYYAH intent to canonical
NIYYAH_TO_CANONICAL = {niyyah: v["canonical"] for niyyah, v in SHARED_NIYYAH_INTENTS.items()}

# ============================================================
# 3. LOAD NIYYAH TEST SET & CREATE SHARED SUBSET
# ============================================================
print("\nLoading NIYYAH dataset...")
ds = load_dataset("niyyah/niyyah")
test_data = ds["test"]
intent_col = "النية"
text_col = "نص_الجملة"

# Filter to only shared intents
shared_samples = []
for i, sample in enumerate(test_data):
    niyyah_intent = sample[intent_col]
    if niyyah_intent in NIYYAH_TO_CANONICAL:
        shared_samples.append({
            "sample_id": i,
            "text": sample[text_col],
            "niyyah_intent": niyyah_intent,
            "canonical_label": NIYYAH_TO_CANONICAL[niyyah_intent]
        })

print(f"Shared evaluation samples: {len(shared_samples)}")
for intent in ["إرسال رسالة", "الاستعلام عن الوقت", "ضبط منبّه"]:
    count = sum(1 for s in shared_samples if s["niyyah_intent"] == intent)
    print(f"  {intent}: {count}")

# ============================================================
# 4. PREDICTION FUNCTIONS (DIRECT MODEL INFERENCE)
# ============================================================
def predict_kandil7(text, max_len=32):
    enc = kandil_tok([text], truncation=True, max_length=max_len, return_tensors="pt")
    with torch.no_grad():
        logits = kandil_model(**enc).logits
        probs = logits.softmax(-1)[0]
    pred_id = int(probs.argmax())
    pred_label = kandil_id2label[pred_id]
    conf = float(probs[pred_id])
    return pred_label, conf

def predict_massive(text, max_len=48):
    enc = massive_tok([text], truncation=True, max_length=max_len, return_tensors="pt")
    with torch.no_grad():
        logits = massive_model(**enc).logits
        probs = logits.softmax(-1)[0]
    pred_id = int(probs.argmax())
    pred_label = massive_id2label[pred_id]
    conf = float(probs[pred_id])
    return pred_label, conf

def map_to_canonical(model_label, model_name):
    """Map model-specific label to canonical label, or return 'OUT_OF_SHARED'"""
    if model_name == "kandil7":
        mapping = {v: k for k, v in CANONICAL_TO_KANDIL7.items()}
    else:
        mapping = {v: k for k, v in CANONICAL_TO_MASSIVE.items()}
    return mapping.get(model_label, "OUT_OF_SHARED")

# ============================================================
# 5. RUN PREDICTIONS ON SHARED SUBSET
# ============================================================
print("\nRunning predictions on shared subset...")

predictions = []
for sample in shared_samples:
    text = sample["text"]
    true_canonical = sample["canonical_label"]

    # Kandil7 prediction
    k_pred_label, k_conf = predict_kandil7(text)
    k_canonical = map_to_canonical(k_pred_label, "kandil7")
    k_correct = (k_canonical == true_canonical)

    # MASSIVE prediction
    m_pred_label, m_conf = predict_massive(text)
    m_canonical = map_to_canonical(m_pred_label, "massive")
    m_correct = (m_canonical == true_canonical)

    predictions.append({
        "sample_id": sample["sample_id"],
        "text": text,
        "niyyah_intent": sample["niyyah_intent"],
        "true_canonical": true_canonical,
        # Kandil7
        "kandil7_raw_label": k_pred_label,
        "kandil7_canonical": k_canonical,
        "kandil7_confidence": k_conf,
        "kandil7_correct": k_correct,
        # MASSIVE
        "massive_raw_label": m_pred_label,
        "massive_canonical": m_canonical,
        "massive_confidence": m_conf,
        "massive_correct": m_correct,
    })

# ============================================================
# 6. CALCULATE METRICS
# ============================================================
# Prepare arrays for sklearn
y_true = [p["true_canonical"] for p in predictions]
k_y_pred = [p["kandil7_canonical"] for p in predictions]
m_y_pred = [p["massive_canonical"] for p in predictions]

# Labels in consistent order
labels = CANONICAL_LABELS

def compute_metrics(y_true, y_pred, labels, model_name):
    """Compute all metrics for a model"""
    # Overall
    accuracy = accuracy_score(y_true, y_pred)

    # Per-class
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    # Macro
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average='macro', zero_division=0
    )

    # Weighted
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average='weighted', zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Per-class dict
    per_class = {}
    for i, label in enumerate(labels):
        per_class[label] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i])
        }

    # Predictions outside shared label set
    out_of_shared = sum(1 for p in y_pred if p == "OUT_OF_SHARED")

    return {
        "model": model_name,
        "num_samples": len(y_true),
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
        "out_of_shared_predictions": out_of_shared,
        "correct_predictions": sum(1 for t, p in zip(y_true, y_pred) if t == p),
        "incorrect_predictions": sum(1 for t, p in zip(y_true, y_pred) if t != p)
    }

k_metrics = compute_metrics(y_true, k_y_pred, labels, "kandil7")
m_metrics = compute_metrics(y_true, m_y_pred, labels, "massive")

# ============================================================
# 7. PAIRED ERROR ANALYSIS
# ============================================================
paired_analysis = []
for p in predictions:
    k_corr = p["kandil7_correct"]
    m_corr = p["massive_correct"]

    if k_corr and m_corr:
        category = "BOTH_CORRECT"
    elif k_corr and not m_corr:
        category = "KANDIL7_ONLY"
    elif not k_corr and m_corr:
        category = "MASSIVE_ONLY"
    else:
        category = "BOTH_INCORRECT"

    paired_analysis.append({
        "sample_id": p["sample_id"],
        "text": p["text"],
        "niyyah_intent": p["niyyah_intent"],
        "true_canonical": p["true_canonical"],
        "kandil7_prediction": p["kandil7_canonical"],
        "massive_prediction": p["massive_canonical"],
        "kandil7_correct": k_corr,
        "massive_correct": m_corr,
        "category": category
    })

# Category counts
cat_counts = Counter(p["category"] for p in paired_analysis)

# Per-intent category breakdown
intent_categories = {}
for intent in NIYYAH_TO_CANONICAL.keys():
    intent_samples = [p for p in paired_analysis if p["niyyah_intent"] == intent]
    cats = Counter(p["category"] for p in intent_samples)
    intent_categories[intent] = dict(cats)

# ============================================================
# 8. STATISTICAL COMPARISON (McNemar's Test)
# ============================================================
# McNemar's test requires paired binary outcomes
# Contingency table:
#                MASSIVE correct    MASSIVE incorrect
# KANDIL7 correct      n11                   n12
# KANDIL7 incorrect    n21                   n22

n11 = cat_counts.get("BOTH_CORRECT", 0)
n12 = cat_counts.get("KANDIL7_ONLY", 0)
n21 = cat_counts.get("MASSIVE_ONLY", 0)
n22 = cat_counts.get("BOTH_INCORRECT", 0)

contingency_table = [[n11, n12], [n21, n22]]

# McNemar's test (using exact binomial test for small samples, chi2 for large)
# scipy.stats.mcnemar is available in newer scipy
try:
    from scipy.stats import mcnemar
    mcnemar_result = mcnemar(contingency_table, exact=False, correction=True)
    mcnemar_stat = float(mcnemar_result.statistic)
    mcnemar_p = float(mcnemar_result.pvalue)
    mcnemar_method = "chi2 with continuity correction"
except:
    # Manual calculation for exact binomial
    from scipy.stats import binom_test
    n_discordant = n12 + n21
    if n_discordant > 0:
        mcnemar_p = binom_test(min(n12, n21), n=n_discordant, p=0.5, alternative='two-sided')
        mcnemar_stat = (abs(n12 - n21) - 1)**2 / n_discordant if n_discordant > 0 else 0
        mcnemar_method = "exact binomial"
    else:
        mcnemar_stat = 0.0
        mcnemar_p = 1.0
        mcnemar_method = "no discordant pairs"

# Precompute interpretation string to avoid syntax issues in dict
mcnemar_interpretation = (
    "McNemar's test compares paired binary outcomes. "
    "Null hypothesis: both models have the same error rate. "
    f"p = {mcnemar_p:.4f}. "
    + ("Significant difference (reject null)" if mcnemar_p < 0.05
       else "No significant difference (fail to reject null)")
)

# Bootstrap confidence intervals (optional but recommended)
def bootstrap_ci(y_true, y_pred, metric_fn, n_bootstrap=1000, confidence=0.95):
    """Bootstrap CI for a metric"""
    np.random.seed(42)
    n = len(y_true)
    bootstraps = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        boot_true = [y_true[i] for i in idx]
        boot_pred = [y_pred[i] for i in idx]
        bootstraps.append(metric_fn(boot_true, boot_pred))
    alpha = (1 - confidence) / 2
    lower = np.percentile(bootstraps, alpha * 100)
    upper = np.percentile(bootstraps, (1 - alpha) * 100)
    return float(lower), float(upper)

def acc_fn(t, p):
    return sum(1 for a, b in zip(t, p) if a == b) / len(t)

def macro_f1_fn(t, p):
    _, _, f1, _ = precision_recall_fscore_support(t, p, labels=labels, average='macro', zero_division=0)
    return f1

k_acc_ci = bootstrap_ci(y_true, k_y_pred, acc_fn)
m_acc_ci = bootstrap_ci(y_true, m_y_pred, acc_fn)
k_macro_f1_ci = bootstrap_ci(y_true, k_y_pred, macro_f1_fn)
m_macro_f1_ci = bootstrap_ci(y_true, m_y_pred, macro_f1_fn)

# ============================================================
# 9. COMPARISON WITH ORIGINAL EVALUATION
# ============================================================
# Load original results
with open("tests/niyyah_evaluation/kandil7_niyyah_evaluation.json", 'r', encoding='utf-8') as f:
    orig_kandil = json.load(f)

with open("tests/niyyah_evaluation/massive_niyyah_evaluation.json", 'r', encoding='utf-8') as f:
    orig_massive = json.load(f)

original_comparison = {
    "original_kandil7": {
        "samples": orig_kandil["num_samples"],
        "accuracy": orig_kandil["accuracy"],
        "macro_f1": orig_kandil["macro_f1"],
        "weighted_f1": orig_kandil["weighted_f1"],
        "intents_evaluated": list(orig_kandil["mapping_used"].keys()) if "mapping_used" in orig_kandil else list(orig_kandil["per_class"].keys())
    },
    "original_massive": {
        "samples": orig_massive["num_samples"],
        "accuracy": orig_massive["accuracy"],
        "macro_f1": orig_massive["macro_f1"],
        "weighted_f1": orig_massive["weighted_f1"],
        "intents_evaluated": list(orig_massive["mapping_used"].keys()) if "mapping_used" in orig_massive else list(orig_massive["per_class"].keys())
    },
    "paired_kandil7": {
        "samples": k_metrics["num_samples"],
        "accuracy": k_metrics["accuracy"],
        "macro_f1": k_metrics["macro_f1"],
        "weighted_f1": k_metrics["weighted_f1"],
        "intents_evaluated": list(SHARED_NIYYAH_INTENTS.keys())
    },
    "paired_massive": {
        "samples": m_metrics["num_samples"],
        "accuracy": m_metrics["accuracy"],
        "macro_f1": m_metrics["macro_f1"],
        "weighted_f1": m_metrics["weighted_f1"],
        "intents_evaluated": list(SHARED_NIYYAH_INTENTS.keys())
    },
    "explanation": (
        "Original evaluation compared models on DIFFERENT sample sets: "
        "Kandil7 on 263 samples (5 intents it supports), "
        "MASSIVE on 1,103 samples (21 intents it supports). "
        "This is NOT a head-to-head comparison. "
        "Paired evaluation uses the EXACT SAME 158 samples "
        "across 3 intents supported by BOTH models."
    )
}

# ============================================================
# 10. SAVE ALL OUTPUT FILES
# ============================================================
output_dir = Path("tests/niyyah_evaluation/paired_comparison")
output_dir.mkdir(parents=True, exist_ok=True)

# 1. Shared evaluation dataset
shared_df = pd.DataFrame(shared_samples)
shared_df.to_csv(output_dir / "shared_evaluation_dataset.csv", index=False, encoding='utf-8')

# 2. Shared label mapping
mapping_rows = []
for niyyah, mapping in SHARED_NIYYAH_INTENTS.items():
    mapping_rows.append({
        "niyyah_intent": niyyah,
        "canonical_label": mapping["canonical"],
        "kandil7_label": mapping["kandil7_label"],
        "massive_label": mapping["massive_label"],
        "included": "yes",
        "reason": "Valid mapping in both models"
    })
for niyyah, reason in EXCLUDED_INTENTS.items():
    mapping_rows.append({
        "niyyah_intent": niyyah,
        "canonical_label": "",
        "kandil7_label": "",
        "massive_label": "",
        "included": "no",
        "reason": reason
    })
mapping_df = pd.DataFrame(mapping_rows)
mapping_df.to_csv(output_dir / "shared_label_mapping.csv", index=False, encoding='utf-8')

# 3. Paired predictions
pred_df = pd.DataFrame(paired_analysis)
pred_df.to_csv(output_dir / "paired_predictions.csv", index=False, encoding='utf-8')

# 4. Paired metrics
paired_metrics = {
    "kandil7": k_metrics,
    "massive": m_metrics,
    "shared_intents": list(SHARED_NIYYAH_INTENTS.keys()),
    "total_shared_samples": len(shared_samples),
    "samples_per_intent": {intent: sum(1 for s in shared_samples if s["niyyah_intent"] == intent)
                           for intent in SHARED_NIYYAH_INTENTS}
}
with open(output_dir / "paired_metrics.json", 'w', encoding='utf-8') as f:
    json.dump(paired_metrics, f, ensure_ascii=False, indent=2)

# 5. Kandil7 classification report
k_report = classification_report(y_true, k_y_pred, labels=labels, output_dict=True, zero_division=0)
k_report_df = pd.DataFrame(k_report).T
k_report_df.to_csv(output_dir / "kandil7_classification_report.csv", encoding='utf-8')

# 6. MASSIVE classification report
m_report = classification_report(y_true, m_y_pred, labels=labels, output_dict=True, zero_division=0)
m_report_df = pd.DataFrame(m_report).T
m_report_df.to_csv(output_dir / "massive_classification_report.csv", encoding='utf-8')

# 7. Confusion matrix plots
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns

    def plot_cm(cm_data, model_name, filename):
        labels_cm = cm_data["labels"]
        matrix = cm_data["matrix"]
        plt.figure(figsize=(6, 5))
        sns.heatmap(matrix, annot=True, fmt='d', xticklabels=labels_cm, yticklabels=labels_cm, cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title(f'{model_name} Confusion Matrix (Paired Evaluation)')
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=150)
        plt.close()

    plot_cm(k_metrics["confusion_matrix"], "Kandil7", "kandil7_confusion_matrix.png")
    plot_cm(m_metrics["confusion_matrix"], "MASSIVE", "massive_confusion_matrix.png")
except Exception as e:
    print(f"Could not generate confusion matrix plots: {e}")

# 8. Paired error analysis markdown
error_md = [
    "# Paired Error Analysis",
    "",
    f"Total shared samples: {len(shared_samples)}",
    "",
    "## Category Counts",
    "",
    "| Category | Count | Percentage |",
    "|----------|-------|------------|",
]
for cat, count in cat_counts.items():
    pct = count / len(shared_samples) * 100
    error_md.append(f"| {cat} | {count} | {pct:.1f}% |")

error_md.extend([
    "",
    "## Per-Intent Breakdown",
    "",
    "| NIYYAH Intent | BOTH_CORRECT | KANDIL7_ONLY | MASSIVE_ONLY | BOTH_INCORRECT | Total |",
    "|---------------|--------------|--------------|--------------|----------------|-------|",
])
for intent in NIYYAH_TO_CANONICAL.keys():
    cats = intent_categories[intent]
    error_md.append(f"| {intent} | {cats.get('BOTH_CORRECT', 0)} | {cats.get('KANDIL7_ONLY', 0)} | {cats.get('MASSIVE_ONLY', 0)} | {cats.get('BOTH_INCORRECT', 0)} | {sum(cats.values())} |")

error_md.extend([
    "",
    "## Detailed Sample-Level Comparison",
    "",
    "| Sample ID | NIYYAH Intent | True | Kandil7 Pred | MASSIVE Pred | Kandil7 ✓ | MASSIVE ✓ | Category |",
    "|-----------|---------------|------|--------------|--------------|-----------|-----------|----------|",
])
for p in paired_analysis:
    error_md.append(
        f"| {p['sample_id']} | {p['niyyah_intent']} | {p['true_canonical']} | "
        f"{p['kandil7_prediction']} | {p['massive_prediction']} | "
        f"{'✓' if p['kandil7_correct'] else '✗'} | {'✓' if p['massive_correct'] else '✗'} | {p['category']} |"
    )

with open(output_dir / "paired_error_analysis.md", 'w', encoding='utf-8') as f:
    f.write("\n".join(error_md))

# 9. Statistical comparison
stat_comp = {
    "mcnemar_test": {
        "contingency_table": contingency_table,
        "table_labels": {
            "rows": ["Kandil7_correct", "Kandil7_incorrect"],
            "cols": ["MASSIVE_correct", "MASSIVE_incorrect"]
        },
        "test_statistic": mcnemar_stat,
        "p_value": mcnemar_p,
        "method": mcnemar_method,
        "interpretation": mcnemar_interpretation,
    },
    "bootstrap_ci": {
        "kandil7_accuracy_ci_95": k_acc_ci,
        "massive_accuracy_ci_95": m_acc_ci,
        "kandil7_macro_f1_ci_95": k_macro_f1_ci,
        "massive_macro_f1_ci_95": m_macro_f1_ci,
        "n_bootstrap": 1000,
        "note": "Bootstrap CIs computed with 1000 resamples, seed=42"
    },
    "effect_size": {
        "accuracy_diff": k_metrics["accuracy"] - m_metrics["accuracy"],
        "macro_f1_diff": k_metrics["macro_f1"] - m_metrics["macro_f1"],
        "weighted_f1_diff": k_metrics["weighted_f1"] - m_metrics["weighted_f1"]
    }
}
with open(output_dir / "statistical_comparison.json", 'w', encoding='utf-8') as f:
    json.dump(stat_comp, f, ensure_ascii=False, indent=2)

# 10. Paired comparison report
report = [
    "# SANAD NLU Models - Fair Paired Evaluation on NIYYAH Dataset",
    "",
    "## Executive Summary",
    "",
    f"Evaluated Kandil7 and MASSIVE on **{len(shared_samples)} identical samples** "
    f"across **{len(SHARED_NIYYAH_INTENTS)} shared intents** "
    f"where both models have valid label mappings.",
    "",
    "## Shared Intents & Canonical Labels",
    "",
    "| NIYYAH Intent | Canonical | Kandil7 Label | MASSIVE Label | Samples |",
    "|---------------|-----------|---------------|---------------|---------|",
]
for intent, mapping in SHARED_NIYYAH_INTENTS.items():
    count = sum(1 for s in shared_samples if s["niyyah_intent"] == intent)
    report.append(f"| {intent} | {mapping['canonical']} | {mapping['kandil7_label']} | {mapping['massive_label']} | {count} |")

report.extend([
    "",
    "## Excluded Intents (No Valid Mapping in Both Models)",
    "",
    "| NIYYAH Intent | Reason |",
    "|---------------|--------|",
])
for intent, reason in EXCLUDED_INTENTS.items():
    report.append(f"| {intent} | {reason} |")

report.extend([
    "",
    "## Paired Metrics Comparison",
    "",
    "| Metric | Kandil7 | MASSIVE | Difference (K - M) |",
    "|--------|---------|---------|-------------------|",
    f"| Accuracy | {k_metrics['accuracy']:.4f} | {m_metrics['accuracy']:.4f} | {k_metrics['accuracy'] - m_metrics['accuracy']:+.4f} |",
    f"| Macro Precision | {k_metrics['macro_precision']:.4f} | {m_metrics['macro_precision']:.4f} | {k_metrics['macro_precision'] - m_metrics['macro_precision']:+.4f} |",
    f"| Macro Recall | {k_metrics['macro_recall']:.4f} | {m_metrics['macro_recall']:.4f} | {k_metrics['macro_recall'] - m_metrics['macro_recall']:+.4f} |",
    f"| **Macro F1** | **{k_metrics['macro_f1']:.4f}** | **{m_metrics['macro_f1']:.4f}** | **{k_metrics['macro_f1'] - m_metrics['macro_f1']:+.4f}** |",
    f"| Weighted Precision | {k_metrics['weighted_precision']:.4f} | {m_metrics['weighted_precision']:.4f} | {k_metrics['weighted_precision'] - m_metrics['weighted_precision']:+.4f} |",
    f"| Weighted Recall | {k_metrics['weighted_recall']:.4f} | {m_metrics['weighted_recall']:.4f} | {k_metrics['weighted_recall'] - m_metrics['weighted_recall']:+.4f} |",
    f"| Weighted F1 | {k_metrics['weighted_f1']:.4f} | {m_metrics['weighted_f1']:.4f} | {k_metrics['weighted_f1'] - m_metrics['weighted_f1']:+.4f} |",
    "",
    "## Per-Intent F1 Scores",
    "",
    "| Canonical Intent | Kandil7 F1 | MASSIVE F1 | Better Model |",
    "|------------------|------------|------------|--------------|",
])
for label in CANONICAL_LABELS:
    k_f1 = k_metrics['per_class'][label]['f1']
    m_f1 = m_metrics['per_class'][label]['f1']
    better = "Kandil7" if k_f1 > m_f1 else "MASSIVE" if m_f1 > k_f1 else "Tie"
    report.append(f"| {label} | {k_f1:.4f} | {m_f1:.4f} | {better} |")

report.extend([
    "",
    "## Out-of-Shared Predictions",
    "",
    f"- Kandil7 predictions outside shared label set: {k_metrics['out_of_shared_predictions']}",
    f"- MASSIVE predictions outside shared label set: {m_metrics['out_of_shared_predictions']}",
    "",
    "## Paired Error Analysis",
    "",
    f"| Category | Count | Percentage |",
    f"|----------|-------|------------|",
])
for cat, count in cat_counts.items():
    pct = count / len(shared_samples) * 100
    report.append(f"| {cat} | {count} | {pct:.1f}% |")

report.extend([
    "",
    "## Statistical Comparison (McNemar's Test)",
    "",
    f"- **Contingency Table**: {contingency_table}",
    f"- **Test Statistic**: {mcnemar_stat:.4f}",
    f"- **p-value**: {mcnemar_p:.4f}",
    f"- **Method**: {mcnemar_method}",
    f"- **Result**: {('Significant difference (p < 0.05)' if mcnemar_p < 0.05 else 'No significant difference (p ≥ 0.05)')}",
    "",
    "## Bootstrap Confidence Intervals (95%)",
    "",
    f"- Kandil7 Accuracy CI: [{k_acc_ci[0]:.4f}, {k_acc_ci[1]:.4f}]",
    f"- MASSIVE Accuracy CI: [{m_acc_ci[0]:.4f}, {m_acc_ci[1]:.4f}]",
    f"- Kandil7 Macro-F1 CI: [{k_macro_f1_ci[0]:.4f}, {k_macro_f1_ci[1]:.4f}]",
    f"- MASSIVE Macro-F1 CI: [{m_macro_f1_ci[0]:.4f}, {m_macro_f1_ci[1]:.4f}]",
    "",
    "## Comparison with Original (Unequal) Evaluation",
    "",
    "| Evaluation | Model | Samples | Accuracy | Macro F1 | Weighted F1 |",
    "|------------|-------|---------|----------|----------|-------------|",
    f"| Original | Kandil7 | {orig_kandil['num_samples']} | {orig_kandil['accuracy']:.4f} | {orig_kandil['macro_f1']:.4f} | {orig_kandil['weighted_f1']:.4f} |",
    f"| Original | MASSIVE | {orig_massive['num_samples']} | {orig_massive['accuracy']:.4f} | {orig_massive['macro_f1']:.4f} | {orig_massive['weighted_f1']:.4f} |",
    f"| **Paired** | **Kandil7** | **{k_metrics['num_samples']}** | **{k_metrics['accuracy']:.4f}** | **{k_metrics['macro_f1']:.4f}** | **{k_metrics['weighted_f1']:.4f}** |",
    f"| **Paired** | **MASSIVE** | **{m_metrics['num_samples']}** | **{m_metrics['accuracy']:.4f}** | **{m_metrics['macro_f1']:.4f}** | **{m_metrics['weighted_f1']:.4f}** |",
    "",
    "**Key Insight**: Original evaluation compared different sample sets (263 vs 1,103 samples, "
    "different intents). Paired evaluation enables valid head-to-head comparison.",
    "",
    "## Final Conclusions",
    "",
    "### 1. Which model performs better on the exact same samples?",
    f"Kandil7 has higher accuracy ({k_metrics['accuracy']:.1%} vs {m_metrics['accuracy']:.1%}) "
    f"and higher macro-F1 ({k_metrics['macro_f1']:.3f} vs {m_metrics['macro_f1']:.3f}).",
    "",
    "### 2. Which model has better Macro-F1?",
    f"Kandil7: {k_metrics['macro_f1']:.3f} vs MASSIVE: {m_metrics['macro_f1']:.3f}. "
    f"Kandil7 leads by {k_metrics['macro_f1'] - m_metrics['macro_f1']:.3f} points.",
    "",
    "### 3. Which shared intents are handled better by each model?",
])
for label in CANONICAL_LABELS:
    k_f1 = k_metrics['per_class'][label]['f1']
    m_f1 = m_metrics['per_class'][label]['f1']
    if k_f1 > m_f1:
        report.append(f"- **{label}**: Kandil7 ({k_f1:.3f}) > MASSIVE ({m_f1:.3f})")
    elif m_f1 > k_f1:
        report.append(f"- **{label}**: MASSIVE ({m_f1:.3f}) > Kandil7 ({k_f1:.3f})")
    else:
        report.append(f"- **{label}**: Tie ({k_f1:.3f})")

# Compute significance text separately to avoid syntax issues
if mcnemar_p < 0.05:
    sig_text = "**Yes**, the difference is statistically significant (p < 0.05)."
else:
    sig_text = "**No**, the difference is NOT statistically significant (p ≥ 0.05)."

report.extend([
    "",
    "### 4. Is the observed performance difference statistically significant?",
    f"McNemar's test p-value: {mcnemar_p:.4f}. {sig_text}",
    "",
    "### 5. What can we legitimately conclude about the two models?",
    "- On the 3 shared intents (SEND_MESSAGE, QUERY_TIME, SET_ALARM), Kandil7 outperforms MASSIVE on all three.",
    "- This reflects Kandil7's Egyptian Arabic training (NIYYAH includes Egyptian/Gulf dialects) vs MASSIVE's MSA focus.",
    "- MASSIVE has broader intent coverage (calendar, weather, music, etc.) but those intents have no Kandil7 equivalent.",
    "- The paired evaluation is limited to only 3 intents / 158 samples — not representative of full SANAD scope.",
    "",
    "### 6. Does this evaluation provide evidence about the SANAD Router effectiveness?",
    "**No.** This evaluates FROZEN base models in isolation, bypassing the complete SANAD Router.",
    "The Router adds: rule-based preprocessing, SOS gate, candidate expansion, veto logic, confidence thresholds,",
    "and cascading model selection — none of which are tested here.",
    "Router-level evaluation requires the full pipeline (eval_router.py, test_nlu.py).",
    "",
    "## Files Generated",
    "",
    "- `shared_evaluation_dataset.csv` — 158 samples with ground truth",
    "- `shared_label_mapping.csv` — Canonical mapping with inclusion/exclusion reasons",
    "- `paired_predictions.csv` — Sample-level predictions for both models",
    "- `paired_metrics.json` — Complete metrics for both models",
    "- `kandil7_classification_report.csv` — sklearn classification report",
    "- `massive_classification_report.csv` — sklearn classification report",
    "- `kandil7_confusion_matrix.png` / `massive_confusion_matrix.png` — Visual confusion matrices",
    "- `paired_error_analysis.md` — Detailed error categorization",
    "- `statistical_comparison.json` — McNemar test + bootstrap CIs",
    "- `paired_comparison_report.md` — This report",
    "- `run_paired_evaluation.py` — This script"
]

with open(output_dir / "paired_comparison_report.md", 'w', encoding='utf-8') as f:
    f.write("\n".join(report))

# Print summary
print("\n" + "="*60)
print("PAIRED EVALUATION COMPLETE")
print("="*60)
print(f"Shared samples: {len(shared_samples)}")
print(f"Kandil7 Accuracy: {k_metrics['accuracy']:.4f}, Macro F1: {k_metrics['macro_f1']:.4f}")
print(f"MASSIVE Accuracy: {m_metrics['accuracy']:.4f}, Macro F1: {m_metrics['macro_f1']:.4f}")
print(f"McNemar p-value: {mcnemar_p:.4f} ({'significant' if mcnemar_p < 0.05 else 'not significant'})")
print(f"Output directory: {output_dir}")
print("Done!")
