# Kandil7 MARBERT — Verified Accuracy Report (SANAD NLU)

**Status:** verified against project files (no fabrication). All figures below are read directly from `data/derived/`, `models/kandil7_marbert/config.json`, and `scripts/train_save_kandil7.py`.

---

## 1. Headline results

Kandil7 is a MARBERT-based intent classifier for the SANAD call/message/emergency domain (10 classes). It runs *after* rule-based routing in `nlu_router.py` and maps its labels via `KANDIL_MAP` (`call_contact → CALL_CONTACT`, `send_whatsapp`/`send_voice_message → SEND_MESSAGE`).

### Official Kandil7 results — primary metric

**Evaluation dataset:** Deduplicated Test Set  
**Number of test samples:** 86  
**Accuracy on the Deduplicated Test Set:** **96.5%** (seed 0, saved model at `models/kandil7_marbert`)  
**Macro-F1 on the Deduplicated Test Set:** **96.2%** (seed 0)

These results were obtained after removing duplicate samples from the test dataset. They correspond to the saved model with seed 0 (training: seed=0, epochs=10, lr=3e-5, batch=16, max_len=32, AdamW + linear warmup (10%)).

### Seed 0 — full results across all splits (saved checkpoint at `models/kandil7_marbert`)

| Split | n | Accuracy | macro-F1 | Source | Role |
|-------|---|----------|----------|--------|------|
| test_dedup | 86 | **96.5%** (0.965) | **96.2%** (0.962) | `data/derived/kandil7_final_model_eval.txt` line 3 | **Primary** |
| test_original | 102 | 97.1% (0.971) | 97.5% (0.975) | `data/derived/kandil7_final_model_eval.txt` line 2 | Secondary reference — original test split (before dedup) |
| eval_dedup | 19 | 100% (1.000) | 100% (1.000) | `data/derived/kandil7_final_model_eval.txt` line 3 | Held-out dev/eval split (small n=19 — indicative) |

### 5-seed averages (`data/derived/marbert_kandil7_results.json`)

| Split | n | Accuracy (mean ± std) | macro-F1 (mean ± std) | Role |
|-------|---|-----------------------|-----------------------|------|
| test_dedup | 86 | **96.5% ± 0.0** (0.965 ± 0.000) | **97.0% ± 0.6** (0.970 ± 0.006) | Primary (5-seed average) |
| test_original | 102 | 97.6% ± 0.5 (0.976 ± 0.005) | 97.9% ± 0.5 (0.979 ± 0.005) | Secondary reference — original test split |
| eval_dedup | 19 | 100% ± 0.0 (1.000 ± 0.000) | 100% ± 0.0 (1.000 ± 0.000) | Held-out dev/eval split |

Single-seed and five-seed results are reported in separate tables above and are not mixed.  
Per-seed test_dedup accuracies: 0.965 × 5 (identical across seeds).  
Per-seed test_original accuracies: 0.971, 0.971, 0.980, 0.980, 0.980.  
eval_dedup: 1.000 on all 5 seeds (tiny n=19 set — see §6 caveats).

### TF-IDF baseline for context (`data/derived/baseline_kandil7_dedup.txt`)

Char n-gram TF-IDF + LogisticRegression (C=100) on the same splits:

| Split | n | Accuracy | macro-F1 |
|-------|---|----------|----------|
| TEST original | 102 | 96.1% | 95.9% |
| TEST dedup | 86 | 95.3% | 94.5% |
| EVAL dedup | 19 | 100.0% | 100.0% |

Kandil7 MARBERT improves over the TF-IDF baseline on test_original (97.1% vs 96.1% acc) and test_dedup (96.5% vs 95.3% acc).

---

## 2. What was measured

| Item | Value |
|------|-------|
| Base model | `UBC-NLP/MARBERT` (Arabic BERT, 12-layer, hidden 768, 12 heads, vocab 100k, max position 512) |
| Task | Single-label sequence classification, `BertForSequenceClassification` |
| Classes (10) | call_contact, device_control, emergency, open_app, read_contacts, read_missed_calls, read_time, send_voice_message, send_whatsapp, set_alarm |
| Dataset | Egyptian Voice Commands — `raw/egyptian-voice-commands/egyptian_voice_commands/*.jsonl` |
| Raw splits | train=665, eval=49, test=102 |
| Dedup splits | train=661, eval=19, test=86 (dropped indices per `data/derived/kandil7_dedup_index.json`) |
| Label source | `messages[-1].content.function` from JSONL records |
| Saved checkpoint | `models/kandil7_marbert` (config: `transformers_version` 5.26.0, `problem_type` single_label_classification) |

These are **held-out test metrics**, not validation metrics: test_original/test_dedup are the held-out test split; eval_dedup is a held-out dev/eval split.

---

## 3. Comparison with ARBERTv2 — not directly comparable

| Model | Dataset | Task | Metric type | Value |
|-------|---------|------|-------------|-------|
| Kandil7 MARBERT | Egyptian Voice Commands (dialect voice commands) | 10 intent classes | held-out test (dedup, primary) | acc 96.5%, macro-F1 96.2% (seed 0, primary); acc 97.1%, macro-F1 97.5% (original test, secondary) |
| ARBERTv2 (`models/ARBERTv2_C_inv_freq`) | MASSIVE ar-SA | 60 intent classes | validation | acc 85.0%, macro-F1 81.79% |

**Verdict:** Kandil7 and ARBERTv2 solve different problems on different data (10 dialect voice-command classes vs 60-class MASSIVE ar-SA; test vs validation metrics; single saved seed vs baseline documentation). Their numbers must **not** be compared head-to-head. No same-data head-to-head exists in the repo. Both are strong within their own domains; neither figure implies superiority of one model over the other.

---

## 4. What is NOT verified (do not cite as Kandil7 accuracy)

- **Per-class breakdown for Kandil7 itself** — `kandil7_final_model_eval.txt` reports only aggregate accuracy and macro-F1. Per-class precision/recall/F1 for Kandil7 is not present in `data/derived/`. (The per-class table in `baseline_kandil7_dedup.txt` belongs to the TF-IDF baseline, not Kandil7.)
- **`scripts/tests/niyyah_evaluation/kandil7_niyyah_evaluation.json`** — Kandil7 evaluated on `niyyah_test` (n=263, 5 classes): acc=62.7%, macro-F1=33.0%. This is an **out-of-domain** evaluation on a different dataset/different label set; it is **not** Kandil7's accuracy on Egyptian Voice Commands and must not be cited as such.
- **`scripts/tests/niyyah_evaluation/paired_comparison/kandil7_classification_report.csv`** — macro-F1 0.768 on n=158, 3 classes. The exact comparison setup is undocumented in the repo; treat as an experiment artifact only.
- **eval_dedup n=19** — 100% accuracy on a 19-sample set is statistically weak; treat as indicative, not conclusive.

---

## 5. Documentation section ready for insertion

Insert the following block into `docs/evaluation_report.md` (after the "Calls/Messages (Kandil7)" subsection, before "Out of Scope"):

```markdown
### Kandil7 MARBERT — Calls/Messages/Emergency model

Fine-tuned `UBC-NLP/MARBERT` (BertForSequenceClassification, 10 labels) on the Egyptian Voice
Commands dataset (`raw/egyptian-voice-commands/egyptian_voice_commands`), dedup splits:
train=661, eval=19, test=86. Training: seed=0, epochs=10, lr=3e-5, batch=16, max_len=32.
Saved to `models/kandil7_marbert`. These are held-out TEST metrics.

**Primary result (seed 0):**
| Metric | Result |
|--------|--------|
| Evaluation Dataset | Deduplicated Test Set |
| Number of Test Samples | 86 |
| Accuracy on the Deduplicated Test Set | **96.5%** |
| Macro-F1 on the Deduplicated Test Set | **96.2%** |

These results were obtained after removing duplicate samples from the test dataset and correspond to the saved model with seed 0.

| Split | n | Accuracy | macro-F1 | Source | Role |
|-------|---|----------|----------|--------|------|
| test_dedup | 86 | 96.5% | 96.2% | data/derived/kandil7_final_model_eval.txt | Primary |
| test_original | 102 | 97.1% | 97.5% | data/derived/kandil7_final_model_eval.txt | Secondary — original test split (before dedup) |
| eval_dedup | 19 | 100% | 100% | data/derived/kandil7_final_model_eval.txt | Held-out dev/eval (small n=19 — indicative) |

5-seed averages (`data/derived/marbert_kandil7_results.json`):
test_dedup acc 96.5% ± 0.0 / macro-F1 97.0% ± 0.6 (primary);
test_original acc 97.6% ± 0.5 / macro-F1 97.9% ± 0.5 (secondary);
eval_dedup acc 100% ± 0.0 / macro-F1 100% ± 0.0.

TF-IDF baseline on the same splits (data/derived/baseline_kandil7_dedup.txt):
test_original acc 96.1% / macro-F1 95.9% (n=102); test_dedup acc 95.3% / macro-F1 94.5% (n=86);
eval_dedup 100% / 100% (n=19).

**Caveats:** per-class breakdown for Kandil7 is not recorded; eval_dedup n=19 is small.
The `niyyah_test` out-of-domain evaluation (acc 62.7%) is a different dataset and is not
Kandil7's accuracy. Kandil7 vs ARBERTv2 are not directly comparable (different datasets,
10 vs 60 classes, test vs validation metrics).
```

---

## 6. Evidence files

- `data/derived/kandil7_final_model_eval.txt` — seed-0 results (lines 1–3)
- `data/derived/marbert_kandil7_results.json` — 5-seed results
- `data/derived/baseline_kandil7_dedup.txt` — TF-IDF baseline (and `data/derived/baseline_kandil7.txt`: test_original acc 0.961 macro-F1 0.959, n=102)
- `data/derived/kandil7_dedup_index.json` — dropped indices per split
- `models/kandil7_marbert/config.json` — 10-label id2label/label2id, MARBERT config
- `scripts/train_save_kandil7.py` — training script (MODEL=UBC-NLP/MARBERT, LR=3e-5, EPOCHS=10, BATCH=16, SEED=0, MAX_LEN=32)
- `raw/egyptian-voice-commands/egyptian_voice_commands/` — source dataset (train=665, eval=49, test=102 raw)