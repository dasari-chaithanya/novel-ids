"""Task 2 read-only follow-up: per-class best-achievable recall under majority vote over identical inputs (train only)."""
import hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_task2_labels import CLASSES, DATA, load_raw_labels  # noqa: E402

lab = load_raw_labels()
out = {}
for model in ("m1", "m2", "m3"):
    with np.load(DATA / f"{model}_train.npz", allow_pickle=False) as z:
        X = np.ascontiguousarray(z["X"]).reshape(len(z["y"]), -1)
        rid = z["row_id"]
    c = np.array([lab[r.decode()] for r in rid], dtype=np.int64)
    keys = [hashlib.blake2b(x.tobytes(), digest_size=16).digest() for x in X]
    groups = defaultdict(Counter)
    for k, ci in zip(keys, c):
        groups[k][int(ci)] += 1
    vote = {k: g.most_common(1)[0][0] for k, g in groups.items()}
    pred = np.array([vote[k] for k in keys])
    per = {}
    for k in np.unique(c):
        s = c == k
        tp = int((pred[s] == k).sum()); fp = int(((pred == k) & ~s).sum())
        per[CLASSES[k]] = {"support": int(s.sum()), "ceiling_recall": round(tp / s.sum(), 4),
                           "ceiling_precision": round(tp / max(tp + fp, 1), 4)}
    out[model] = per
    print(model, json.dumps(per), flush=True)
Path(r"C:\IDS_task1_binary\ids_v2_framework\task2_ceiling_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
