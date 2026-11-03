"""
Proves the website reproduces training exactly, on the VALIDATION partitions only (sealed tests are not read).

1. Tensor parity: every validation row is re-read from the raw dataset files by its row_id, passed through the
   website's own parser + Gate 2D transform (app/gate2d.py), and compared with the materialised tensor.
2. Label parity: the label parsed from the raw line must agree with the stored binary label.
3. Model parity: the website's inference on those tensors is scored against the labels and compared with the
   validation metrics stored in each checkpoint at selection time (GPU, BF16 autocast), so small differences
   from CPU/FP32 arithmetic are possible and are reported, not hidden.

  python tools/parity_check.py            -> data/reports/parity_report.json
"""
import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.engine import Engine, DEVICE, PRECISION  # noqa: E402
from app.config import REPORTS_DIR  # noqa: E402

GATE2D = Path(r"C:\IDS_task1_binary\phase2_gate2d_materialized_r2")
RAW = Path(r"D:\AI_projects\cyber\IDS\cross_dataset\data\raw")


def raw_lines(ids):
    want = {i.decode() for i in ids}
    out = {}
    with open(RAW / "NSL-KDD" / "KDDTrain+.txt", "rb") as f:
        for i, line in enumerate(f.read().split(b"\n"), 1):
            k = f"nsl_1_{i:07d}"
            if k in want:
                out[k] = line.decode("utf-8")
    for fid in (1, 2, 3, 4):
        if not any(w.startswith(f"unsw_{fid}_") for w in want):
            continue
        with open(RAW / "UNSW-NB15" / f"UNSW-NB15_{fid}.csv", "rb") as f:
            for i, line in enumerate(f.read().split(b"\r\n"), 1):
                k = f"unsw_{fid}_{i:07d}"
                if k in want:
                    out[k] = line.decode("utf-8")
    return out


def labels_for(rid):
    """6-class labels of validation rows from their raw lines (same parser as the console)."""
    from app.gate2d import Gate2D
    from app.config import PARAMS_PATH
    pre = Gate2D(PARAMS_PATH)
    lines = raw_lines(rid)
    lab = np.empty(len(rid), np.int64)
    for i, r in enumerate(rid):
        k = r.decode()
        toks = lines[k].split(",")
        extra = (toks[41:43] if k.startswith("nsl") else toks[47:49]) + [None, None]
        v = pre._label("nsl" if k.startswith("nsl") else "unsw", extra[:2])
        lab[i] = -1 if v is None else v
    return lab


def binary_counts(y, pred):
    return {"tp": int(((pred == 1) & (y == 1)).sum()), "tn": int(((pred == 0) & (y == 0)).sum()),
            "fp": int(((pred == 1) & (y == 0)).sum()), "fn": int(((pred == 0) & (y == 1)).sum())}


def macro_f1(y, pred, k):
    f = []
    for c in range(k):
        sup = (y == c).sum()
        if sup == 0:
            continue
        tp = ((pred == c) & (y == c)).sum()
        p = tp / max((pred == c).sum(), 1)
        r = tp / sup
        f.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
    return float(np.mean(f))


def main():
    e = Engine()
    if e.errors:
        raise SystemExit(f"engine errors: {e.errors}")
    out_path = REPORTS_DIR / "parity_report.json"
    models_only = "--models-only" in sys.argv
    if models_only:
        # tensors were already proven bit-identical by a full run; re-score models on the stored tensors
        report = json.loads(out_path.read_text(encoding="utf-8"))
        if report.get("tensor_parity") != "PASS":
            raise SystemExit("--models-only needs a previous full run with tensor parity PASS")
        report["models"] = {}
    else:
        report = {"partition": "validation", "sealed_tests_read": False, "inputs": {}, "models": {}}
    report["device"], report["precision"] = str(DEVICE), PRECISION
    preds = {}
    for part in ("m1", "m2", "m3"):
        if models_only:
            with np.load(GATE2D / f"{part}_val.npz", allow_pickle=False) as z:
                X, y, rid, ds = z["X"].reshape(len(z["y"]), -1), z["y"], z["row_id"], z["ds"]
                M = z["M"] if "M" in z.files else None
            lab = labels_for(rid)
            key = "M3" if part == "m3" else part.upper()
            inputs = {key: X} if key != "M3" else {"M3": X, "M3_mask": M}
            for m in e.models.values():
                if m.input == key:
                    P = m.logits(inputs)
                    preds.setdefault(m.id, []).append((P.argmax(1), lab, y))
            print(f"[parity] scored {part} ({len(y)} rows)", flush=True)
            continue
        t0 = time.time()
        with np.load(GATE2D / f"{part}_val.npz", allow_pickle=False) as z:
            X, y, rid, ds = z["X"].reshape(len(z["y"]), -1), z["y"], z["row_id"], z["ds"]
            M = z["M"] if "M" in z.files else None
        lines = raw_lines(rid)
        for src in ("nsl", "unsw"):
            sel = np.nonzero(ds == src.encode())[0]
            if not len(sel):
                continue
            text = "\n".join(lines[rid[i].decode()] for i in sel)
            run = e.run(text)
            if run["n_ok"] != len(sel):
                raise SystemExit(f"{part}/{src}: {len(sel) - run['n_ok']} rows failed to parse: {run['row_notes'][:3]}")
            key = "M3" if part == "m3" else part.upper()
            mine = run["inputs"][key]
            diff = np.abs(mine.astype(np.float64) - X[sel].astype(np.float64))
            lab = np.array([-1 if v is None else v for v in run["labels"]])
            rec = {"rows": int(len(sel)), "max_abs_diff": float(diff.max()),
                   "rows_not_bit_identical": int((mine.view(np.uint32) != X[sel].view(np.uint32)).any(1).sum()),
                   "labels_parsed": int((lab >= 0).sum()),
                   "label_binary_agreement": bool(np.all((lab > 0) == (y[sel] == 1)))}
            if M is not None:
                rec["mask_identical"] = bool(np.array_equal(run["inputs"]["M3_mask"], M[sel]))
            report["inputs"][f"{part}_{src}"] = rec
            print(f"[parity] {part}/{src}: {rec}  ({time.time() - t0:.0f}s)", flush=True)
            for mid, P in run["probs"].items():
                if e.models[mid].input == key:
                    preds.setdefault(mid, []).append((P.argmax(1), lab, y[sel]))
    for mid, parts in preds.items():
        m = e.models[mid]
        pred = np.concatenate([p for p, _, _ in parts])
        lab = np.concatenate([l for _, l, _ in parts])
        yb = np.concatenate([b for _, _, b in parts])
        if m.task == 1:
            mine, ref = binary_counts(yb, pred), {k: m.val.get(k) for k in ("tp", "tn", "fp", "fn")}
        else:
            mine = {"macro_f1": round(macro_f1(lab, pred, len(m.classes)), 6),
                    "accuracy": round(float((pred == lab).mean()), 6)}
            ref = {"macro_f1": m.val.get("macro_f1"), "accuracy": m.val.get("accuracy")}
        report["models"][mid] = {"rows": int(len(pred)), "website": mine, "checkpoint_val": ref,
                                 "match": mine == ref}
        print(f"[parity] {mid}: website={mine} checkpoint={ref}", flush=True)
    ok_inputs = all(r["rows_not_bit_identical"] == 0 and r["label_binary_agreement"] and r.get("mask_identical", True)
                    for r in report["inputs"].values())
    report["tensor_parity"] = "PASS" if ok_inputs else "FAIL"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("tensor parity:", report["tensor_parity"])


if __name__ == "__main__":
    main()
