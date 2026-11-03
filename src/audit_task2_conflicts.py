"""
Task 2 conditions C1 + C2 (read-only; train/validation only, sealed tests not read).

C1  Conflict accounting on the ACTUAL model input. Grouping key = exact bytes of the stored model input:
      M1 X (1,12,12) float32, M2 X (1,15,15) float32 (structural padding cells are part of the stored grid),
      M3-B1 X (12,) float32 (the 9x9 grid is a fixed zero-padding of these 12 values, so grouping is equivalent),
      M3-B2 X + mask (the mask separates the sources).
    Reported per partition: unique inputs, conflicting groups / rows, groups with 2 vs >=3 labels,
    within-group label distributions (top patterns), and the relation to the Gate 2D raw-token count.

C2  Exact empirical ceilings for a deterministic classifier f(x) on the evaluated rows:
      accuracy ceiling      = sum_x max_c n_xc / N
      recall ceiling (c)    = sum_x 1[c in A_x] n_xc / sum_x n_xc   (A_x = classes tied for the max at x;
                              optimistic: ties broken in favour of c, each class evaluated separately)
      majority-vote oracle  = one fixed rule (ties -> lowest class index): its per-class P/R/F1 and macro-F1.
    The oracle's precision is what that rule achieves, NOT a precision ceiling. All figures are specific to
    this representation and these rows; they are not intrinsic limits of the dataset.
"""
import hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_task2_labels import CLASSES, DATA, load_raw_labels  # noqa: E402

OUT = Path(r"C:\IDS_task1_binary\ids_v2_framework\task2_conflict_ceiling_audit.json")


def analyse(keys, c, ncls):
    groups = defaultdict(Counter)
    for k, ci in zip(keys, c):
        groups[k][int(ci)] += 1
    conf = [g for g in groups.values() if len(g) > 1]
    patterns = Counter(" + ".join(f"{CLASSES[k]}" for k in sorted(g)) for g in conf)
    res = {"rows": int(len(c)), "unique_inputs": len(groups), "conflicting_groups": len(conf),
           "rows_in_conflicting_groups": int(sum(sum(g.values()) for g in conf)),
           "groups_with_2_labels": sum(len(g) == 2 for g in conf), "groups_with_3plus_labels": sum(len(g) >= 3 for g in conf),
           "top_label_patterns": dict(patterns.most_common(8))}
    best = sum(max(g.values()) for g in groups.values())
    res["accuracy_ceiling"] = round(best / len(c), 6)
    rec = {}
    for k in range(ncls):
        tot = sum(g[k] for g in groups.values())
        if tot == 0:
            rec[CLASSES[k]] = "N/A (no support)"; continue
        hit = sum(g[k] for g in groups.values() if g[k] and g[k] == max(g.values()))
        rec[CLASSES[k]] = round(hit / tot, 4)
    res["recall_ceiling_per_class"] = rec
    vote = {k: min(cl for cl, n in g.items() if n == max(g.values())) for k, g in groups.items()}
    pred = np.array([vote[k] for k in keys])
    oracle, f1s = {}, []
    for k in range(ncls):
        s = c == k
        if not s.any():
            oracle[CLASSES[k]] = "N/A (no support)"; continue
        tp = int((pred[s] == k).sum()); fp = int(((pred == k) & ~s).sum()); fn = int(s.sum() - tp)
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn); f = 2 * p * r / (p + r) if p + r else 0.0
        oracle[CLASSES[k]] = {"support": int(s.sum()), "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}
        f1s.append(f)
    res["majority_vote_oracle"] = {"tie_rule": "lowest class index", "per_class": oracle,
                                   "macro_f1_over_supported_classes": round(float(np.mean(f1s)), 4)}
    return res


def main():
    lab = load_raw_labels()
    rep = {"note": __doc__.strip().splitlines()[0], "sealed_tests_read": False,
           "gate2d_raw_token_reference": {"unsw_catconf_groups": 2346, "unsw_catconf_rows": 40609,
                                          "scope": "Gate 2D raw-token group keys, all UNSW rows (train+val+test) before preprocessing"},
           "models": {}}
    for model, ncls in (("m1", 4), ("m2", 6), ("m3", 6)):
        rep["models"][model] = {}
        for part in ("train", "val"):
            with np.load(DATA / f"{model}_{part}.npz", allow_pickle=False) as z:
                X = np.ascontiguousarray(z["X"]).reshape(len(z["y"]), -1)
                M = np.ascontiguousarray(z["M"]) if "M" in z.files else None
                rid = z["row_id"]
            c = np.array([lab[r.decode()] for r in rid], dtype=np.int64)
            keys = [hashlib.blake2b(x.tobytes(), digest_size=16).digest() for x in X]
            name = "X" if M is None else "X (B1 input)"
            rep["models"][model][part] = {name: analyse(keys, c, ncls)}
            if M is not None:
                keys2 = [hashlib.blake2b(x.tobytes() + m.tobytes(), digest_size=16).digest() for x, m in zip(X, M)]
                rep["models"][model][part]["X+M (B2 input)"] = analyse(keys2, c, ncls)
            print(model, part, json.dumps(rep["models"][model][part])[:1500], flush=True)
    OUT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"REPORT={OUT}")


if __name__ == "__main__":
    main()
