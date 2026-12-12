import json
from collections import Counter
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, classification_report

ROOT = Path("raw/egyptian-voice-commands/egyptian_voice_commands")
DROP = json.loads(Path("data/derived/kandil7_dedup_index.json").read_text(encoding="utf-8"))["drop"]

def load(name, apply_drop):
    X, y = [], []
    drop = set(DROP[name]) if apply_drop else set()
    for i, line in enumerate((ROOT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()):
        if not line.strip() or i in drop:
            continue
        r = json.loads(line)
        try:
            label = json.loads(r["messages"][-1]["content"])["function"]
        except Exception:
            continue                      # الصف المعطوب بيتخطى
        X.append(r["messages"][1]["content"].strip())
        y.append(label)
    return X, y

Xtr, ytr = load("train", True)
Xte_o, yte_o = load("test", False)
Xte_d, yte_d = load("test", True)
Xev_d, yev_d = load("eval", True)

def make(C):
    return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)),
                         LogisticRegression(C=C, max_iter=2000))

out = [f"train(dedup)={len(Xtr)} eval(dedup)={len(Xev_d)} test(original)={len(Xte_o)} test(dedup)={len(Xte_d)}"]
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
best = None
for C in (0.1, 1, 10, 100):
    s = cross_val_score(make(C), Xtr, ytr, groups=Xtr, cv=cv, scoring="f1_macro").mean()
    out.append(f"C={C}: CV macro-F1={s:.3f}")
    if best is None or s > best[0]:
        best = (s, C)

model = make(best[1]).fit(Xtr, ytr)
out.append(f"\nbest C={best[1]}")
for name, X, y in (("TEST original", Xte_o, yte_o), ("TEST dedup", Xte_d, yte_d), ("EVAL dedup", Xev_d, yev_d)):
    p = model.predict(X)
    out.append(f"{name}: n={len(y)} acc={accuracy_score(y, p):.3f} macro-F1={f1_score(y, p, average='macro'):.3f}")

pd_ = model.predict(Xte_d)
out.append("\nTEST dedup class counts: " + str(dict(Counter(yte_d))))
out.append(classification_report(yte_d, pd_, zero_division=0))
out.append("Misclassified (dedup test):")
for t, a, b in zip(Xte_d, yte_d, pd_):
    if a != b:
        out.append(f"  {t} | true={a} pred={b}")

Path("data/derived/baseline_kandil7_dedup.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))