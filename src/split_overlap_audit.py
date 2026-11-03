"""
Data audit (no model is run, no metric computed): how many validation / test rows of the real Gate 2D partitions have
an ENCODED model input that also occurs in the training partition? Gate 2D groups by raw feature tokens (NSL tokens
0-40, UNSW tokens 4-46, excluding IPs/ports and labels), so different raw records that encode identically can still
fall into different partitions. Writes runs/paper_extra/split_overlap_audit.json.

  python split_overlap_audit.py
"""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids_v2_train import DATA, FRAMEWORK  # noqa: E402
from paper_experiments import row_keys  # noqa: E402

OUT = FRAMEWORK / "runs" / "paper_extra" / "split_overlap_audit.json"


def keys(name, m3):
    with np.load(DATA / name, allow_pickle=False) as z:
        X = z["X"]
        if m3:                                  # M3 B1 input = the 12 harmonised features
            X = X.reshape(len(X), -1)[:, :12]
        return row_keys(X)


res = {"note": __doc__.strip().splitlines()[0], "partitions": {}}
for m in ("m1", "m2", "m3"):
    t0 = time.time()
    tr = set(keys(f"{m}_train.npz", m == "m3").tolist())
    rec = {"train_unique_inputs": len(tr)}
    for part in ("val", "test"):
        k = keys(f"{m}_{part}.npz", m == "m3")
        seen = np.fromiter((x in tr for x in k.tolist()), bool, len(k))
        rec[part] = {"rows": int(len(k)), "rows_input_seen_in_train": int(seen.sum()), "share": round(float(seen.mean()), 6)}
    res["partitions"][m] = rec
    print(m, rec, f"{time.time() - t0:.0f}s", flush=True)
OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
print("wrote", OUT)
