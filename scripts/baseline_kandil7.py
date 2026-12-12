import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

ROOT = Path("raw/egyptian-voice-commands/egyptian_voice_commands")

def load(name):
    X, y, skipped = [], [], []
    for i, line in enumerate((ROOT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        try:
            label = json.loads(r["messages"][-1]["content"])["function"]
        except Exception:
            skipped.append(i)          # الصف المعطوب في الأصل بيتخطى، مش بيتصلح
            continue
        X.append(r["messages"][1]["content"])
        y.append(label)
    return X, y, skipped

Xtr, ytr, s1 = load("train")
Xev, yev, s2 = load("eval")
Xte, yte, s3 = load("test")
out = [f"skipped rows: train={s1} eval={s2} test={s3}",
       f"sizes: train={len(Xtr)} eval={len(Xev)} test={len(Xte)}"]

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
A_tr = vec.fit_transform(Xtr)            # الـ fit على train بس
A_ev, A_te = vec.transform(Xev), vec.transform(Xte)

best = None
for C in (0.1, 1, 10, 100):              # الاختيار بالـ eval، مش بالـ test
    m = LogisticRegression(C=C, max_iter=2000).fit(A_tr, ytr)
    f1 = f1_score(yev, m.predict(A_ev), average="macro")
    out.append(f"C={C}: eval macro-F1={f1:.3f}")
    if best is None or f1 > best[0]:
        best = (f1, C, m)

_, C, model = best
pred = model.predict(A_te)               # التست بيتقاس مرة واحدة بس
out.append(f"\nbest C={C}")
out.append(f"TEST accuracy={accuracy_score(yte, pred):.3f} macro-F1={f1_score(yte, pred, average='macro'):.3f}")
out.append(classification_report(yte, pred, zero_division=0))

Path("data/derived").mkdir(parents=True, exist_ok=True)
Path("data/derived/baseline_kandil7.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))