#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run the SANAD NLU router against all 500 utterances in the test dataset.

Produces:
  - predictions.csv      : per-utterance expected vs predicted intent, source, conf
  - evaluation_report.txt: accuracy, macro-F1, weighted-F1, per-intent P/R/F1, confusion matrix
  - misclassified.csv    : list of misclassified utterances with expected vs predicted

Usage: py run_router_evaluation.py
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Add scripts directory to path so we can import the router
SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

try:
    from nlu_router import route
except ImportError as e:
    print(f"ERROR: Cannot import nlu_router from {SCRIPTS_DIR}: {e}")
    print("Make sure the scripts directory is on your Python path.")
    sys.exit(1)

OUT_DIR = Path(__file__).resolve().parent
DATA_PATH = OUT_DIR / "dataset.csv"

# Map expected intents to the intent names the router produces
# The router's route() returns intents like: CALL_CONTACT, SEND_MESSAGE, SOS,
# CONFIRM_SOS, CREATE_MEDICATION_REMINDER, GET_MEDICATION_SCHEDULE,
# MANAGE_MEDICATION, GET_APPOINTMENTS, CREATE_APPOINTMENT, CANCEL_APPOINTMENT,
# UNCLEAR, OUT_OF_SCOPE


def load_dataset(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def evaluate(rows):
    """Run the router on every utterance and collect results."""
    results = []
    for row in rows:
        text = row["utterance"]
        expected = row["expected_intent"]
        try:
            pred = route(text)
            predicted = pred["intent"]
            source = pred["source"]
            conf = pred.get("conf")
            detail = pred.get("detail", "")
        except Exception as e:
            predicted = "ERROR"
            source = "error"
            conf = None
            detail = str(e)
        results.append({
            "id": row["id"],
            "category": row["category"],
            "utterance": text,
            "expected_intent": expected,
            "predicted_intent": predicted,
            "source": source,
            "conf": conf,
            "detail": detail,
            "correct": predicted == expected,
        })
    return results


def compute_metrics(results):
    """Compute accuracy, macro-F1, weighted-F1, per-intent P/R/F1."""
    all_intents = sorted(set(
        r["expected_intent"] for r in results
    ) | set(r["predicted_intent"] for r in results))

    # Per-intent counts
    tp = defaultdict(int)  # true positives
    fp = defaultdict(int)  # false positives
    fn = defaultdict(int)  # false negatives
    support = defaultdict(int)  # true count per intent

    for r in results:
        exp = r["expected_intent"]
        pred = r["predicted_intent"]
        support[exp] += 1
        if exp == pred:
            tp[exp] += 1
        else:
            fp[pred] += 1
            fn[exp] += 1

    # Per-intent P/R/F1
    per_intent = {}
    for intent in all_intents:
        t, f, n = tp[intent], fp[intent], fn[intent]
        precision = t / (t + f) if (t + f) > 0 else 0.0
        recall = t / (t + n) if (t + n) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_intent[intent] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support[intent],
            "tp": t,
            "fp": f,
            "fn": n,
        }

    # Overall accuracy
    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    accuracy = correct / total if total > 0 else 0.0

    # Macro-F1 (unweighted average of per-intent F1)
    macro_f1 = sum(p["f1"] for p in per_intent.values()) / len(per_intent) if per_intent else 0.0

    # Weighted-F1 (weighted by support)
    total_support = sum(p["support"] for p in per_intent.values())
    weighted_f1 = (
        sum(p["f1"] * p["support"] for p in per_intent.values()) / total_support
        if total_support > 0 else 0.0
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "total": total,
        "correct": correct,
        "per_intent": per_intent,
        "all_intents": all_intents,
    }


def confusion_matrix(results, all_intents):
    """Build confusion matrix: rows=expected, cols=predicted."""
    matrix = defaultdict(lambda: defaultdict(int))
    for r in results:
        matrix[r["expected_intent"]][r["predicted_intent"]] += 1
    return matrix


def save_predictions(results, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "id", "category", "utterance", "expected_intent", "predicted_intent",
            "source", "conf", "detail", "correct",
        ])
        w.writeheader()
        for r in results:
            w.writerow(r)


def save_misclassified(results, path):
    misc = [r for r in results if not r["correct"]]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "id", "category", "utterance", "expected_intent", "predicted_intent",
            "source", "conf", "detail", "correct",
        ])
        w.writeheader()
        for r in misc:
            w.writerow(r)
    return misc


def save_report(metrics, matrix, misc, path):
    lines = []
    lines.append("=" * 70)
    lines.append("SANAD NLU Router Evaluation Report")
    lines.append("=" * 70)
    lines.append("")
    lines.append(f"Total utterances:  {metrics['total']}")
    lines.append(f"Correct:           {metrics['correct']}")
    lines.append(f"Incorrect:         {metrics['total'] - metrics['correct']}")
    lines.append(f"Accuracy:          {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    lines.append(f"Macro-F1:          {metrics['macro_f1']:.4f}")
    lines.append(f"Weighted-F1:       {metrics['weighted_f1']:.4f}")
    lines.append(f"Misclassified:     {len(misc)}")
    lines.append("")

    # Per-intent table
    lines.append("-" * 70)
    lines.append("Per-Intent Precision / Recall / F1 / Support")
    lines.append("-" * 70)
    lines.append(f"{'Intent':<28} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    lines.append("-" * 70)
    for intent in metrics["all_intents"]:
        p = metrics["per_intent"][intent]
        lines.append(
            f"{intent:<28} {p['precision']:>10.4f} {p['recall']:>10.4f} "
            f"{p['f1']:>10.4f} {p['support']:>10}"
        )
    lines.append("")

    # Confusion matrix
    lines.append("-" * 70)
    lines.append("Confusion Matrix (rows=expected, cols=predicted)")
    lines.append("-" * 70)
    intents = metrics["all_intents"]
    header = f"{'Expected \\ Predicted':<28}"
    for it in intents:
        header += f" {it:<16}"
    lines.append(header)
    lines.append("-" * 70)
    for exp in intents:
        row = f"{exp:<28}"
        for pred in intents:
            row += f" {matrix[exp][pred]:<16}"
        lines.append(row)
    lines.append("")

    # Misclassified list
    lines.append("-" * 70)
    lines.append("Misclassified Utterances (Expected vs Predicted)")
    lines.append("-" * 70)
    for r in misc:
        conf_str = f"{r['conf']:.2f}" if r["conf"] is not None else "N/A"
        lines.append(
            f"  [{r['id']}] {r['category']:<22} "
            f"Expected={r['expected_intent']:<24} Predicted={r['predicted_intent']:<24} "
            f"Source={r['source']:<12} Conf={conf_str}"
        )
        lines.append(f"       Utterance: {r['utterance']}")
        if r["detail"]:
            lines.append(f"       Detail: {r['detail']}")
    lines.append("")
    lines.append("=" * 70)

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return "\n".join(lines)


def main():
    if not DATA_PATH.exists():
        print(f"ERROR: {DATA_PATH} not found. Run generate_dataset.py first.")
        sys.exit(1)

    rows = load_dataset(DATA_PATH)
    print(f"Loaded {len(rows)} utterances from {DATA_PATH.name}")

    print("Running router on all utterances...")
    results = evaluate(rows)

    metrics = compute_metrics(results)
    matrix = confusion_matrix(results, metrics["all_intents"])
    misc = save_misclassified(results, OUT_DIR / "misclassified.csv")

    save_predictions(results, OUT_DIR / "predictions.csv")
    report_text = save_report(metrics, matrix, misc, OUT_DIR / "evaluation_report.txt")

    print("\n" + report_text)

    print(f"\nSaved:")
    print(f"  {OUT_DIR / 'predictions.csv'}")
    print(f"  {OUT_DIR / 'evaluation_report.txt'}")
    print(f"  {OUT_DIR / 'misclassified.csv'}")


if __name__ == "__main__":
    main()