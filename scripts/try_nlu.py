import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
import sys
from nlu_router import route

print("اكتب جملة (أو exit للخروج)")
while True:
    try:
        t = input("> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if t.lower() in {"exit", "quit", "خروج"}:
        break
    if not t:
        continue
    r = route(t)
    conf = f" conf={r['conf']:.2f}" if r["conf"] is not None else ""
    print(f"  {r['intent']}  [{r['source']}: {r['detail']}{conf}]")
sys.stdout.flush()
os._exit(0)