"""
IDS-MTran paper experiments, part 4: uncertainty from the test set, and the M3 encoded-input overlap in detail.

  python paper_extra2.py bootstrap   paired group-level bootstrap of macro-F1 differences (M1, internal test + KDDTest+)
  python paper_extra2.py m3overlap   M3 sealed-test rows split by whether their encoded input occurs in training, with
                                     label agreement, per family, and model scores on each subset
  python paper_extra2.py all

No model is trained. The bootstrap uses predictions saved at (or regenerated after) each model's one-time evaluation.
m3overlap regenerates M3 test predictions from frozen checkpoints / fitted trees and stops unless they reproduce the
stored one-time macro-F1, as for the McNemar stage; subsets are analysed after the fact and select nothing.

Grouping: rows are resampled in groups of identical ENCODED model input. Every Gate 2D raw-record group lies inside
one such group (identical raw fields give identical inputs), so this is coarser than the raw grouping, keeps every
duplicate and every conflicting-label input together, and is conservative. A group is resampled whole, with all its
rows and labels.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deep_experiments as de  # noqa: E402
import paper_experiments as pe  # noqa: E402
import baselines as bl  # noqa: E402
from ids_v2_train import FRAMEWORK  # noqa: E402

OUT = FRAMEWORK / "runs" / "paper_extra2"
PX = FRAMEWORK / "runs" / "paper_extra" / "predictions"
SEEDS = [42, 43, 44, 45, 46]
B = 2000
CLS6 = ["Normal", "DoS/DDoS", "Recon", "Exploits", "Backdoors", "Generic/Fuzzers"]


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "paper_extra2.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def macro_f1_from_cm(cm):
    """cm[..., true, pred]; macro-F1 over classes with support (as in the paper's metrics)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    sup, pred = cm.sum(-1), cm.sum(-2)
    p = np.divide(tp, pred, out=np.zeros_like(tp, dtype=float), where=pred > 0)
    r = np.divide(tp, sup, out=np.zeros_like(tp, dtype=float), where=sup > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    has = sup > 0
    return (f * has).sum(-1) / has.sum(-1)


def group_cms(gid, y, preds, k):
    """per-group confusion counts: (n_models, G, k, k)"""
    G = gid.max() + 1
    out = np.zeros((len(preds), G, k, k), dtype=np.int32)
    for m, p in enumerate(preds):
        np.add.at(out[m], (gid, y, p), 1)
    return out


# ---------------------------------------------------------------------------------------------- bootstrap
def stage_bootstrap():
    log(f"BOOTSTRAP: paired, groups of identical encoded input, B={B}")
    Xt, yt, _ = de.m1_test()
    Xk, yk, _, _ = de.kddtest()
    res = {"B": B, "grouping": "identical encoded model input (coarser than Gate 2D raw-record groups)", "results": {}}
    rng = np.random.default_rng(20261103)
    for split, X, y6 in (("internal_test", Xt, yt), ("kddtest", Xk, yk)):
        keys = pe.row_keys(X)
        _, gid = np.unique(keys, return_inverse=True)
        G = int(gid.max() + 1)
        res["results"].setdefault(split, {"rows": int(len(y6)), "groups": G})
        draws = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(B)])   # (B, G) group weights
        for t in (1, 2):
            y = (y6 > 0).astype(np.int64) if t == 1 else y6
            k = 2 if t == 1 else 4

            def pred(model, s):
                if model == "full" and split == "internal_test":
                    return np.load(PX / f"task{t}_full_seed{s}_internal_test_pred.npy")
                if model == "xgb":
                    return np.load(PX / f"task{t}_xgb_seed{s}_{split}_pred.npy")
                return np.load(de.OUT / "eval" / f"task{t}_{model}_seed{s}_{split}_pred.npy")

            models = ["full", "cnn", "mlp", "xgb"]
            P = {m: [pred(m, s) for s in SEEDS] for m in models}
            cms = {m: group_cms(gid, y, P[m], k) for m in models}                  # (5, G, k, k)
            point = {m: macro_f1_from_cm(cms[m].sum(1)) for m in models}           # (5,)
            boot = {m: macro_f1_from_cm(np.einsum("bg,sgij->bsij", draws, cms[m], optimize=True)) for m in models}  # (B, 5)
            for other in ("cnn", "mlp", "xgb"):
                d_point = point["full"] - point[other]                           # per seed
                d_boot = boot["full"] - boot[other]                              # (B, 5)
                seed_mean = d_boot.mean(1)                                       # test-group uncertainty of the seed mean
                # two-level: resample seeds too (same groups), only to show the combined spread
                si = rng.integers(0, 5, (B, 5))
                two = np.take_along_axis(d_boot, si, 1).mean(1)
                from scipy.stats import t as tdist
                h = tdist.ppf(0.975, 4) * d_point.std(ddof=1) / np.sqrt(5)
                rec = {"mean_diff": round(float(d_point.mean()), 6),
                       "seed_t_ci": [round(float(d_point.mean() - h), 6), round(float(d_point.mean() + h), 6)],
                       "group_bootstrap_ci": [round(float(np.percentile(seed_mean, 2.5)), 6), round(float(np.percentile(seed_mean, 97.5)), 6)],
                       "two_level_bootstrap_ci": [round(float(np.percentile(two, 2.5)), 6), round(float(np.percentile(two, 97.5)), 6)],
                       "per_seed_group_ci": [[round(float(np.percentile(d_boot[:, i], 2.5)), 6), round(float(np.percentile(d_boot[:, i], 97.5)), 6)] for i in range(5)],
                       "share_boot_full_better": round(float((seed_mean > 0).mean()), 4)}
                res["results"][split][f"task{t}|{other}"] = rec
                log(f"  {split} task{t} full-{other}: {rec['mean_diff']:+.4f}  seed {rec['seed_t_ci']}  group {rec['group_bootstrap_ci']}  two-level {rec['two_level_bootstrap_ci']}")
            # point estimates must equal the stored macro-F1 of each run
            for m in models:
                res["results"][split][f"task{t}|{m}|point_macro_f1"] = [round(float(v), 6) for v in point[m]]
    save(OUT / "bootstrap.json", res)


# ---------------------------------------------------------------------------------------------- M3 overlap
def stage_m3overlap():
    log("M3 OVERLAP: test rows by whether their encoded input occurs in training")
    Xtr, ytr6, str_, _, _ = pe.partition("M3", "train")
    Xte, yte6, ste, _ = bl.load_test("M3")
    ktr, kte = pe.row_keys(Xtr), pe.row_keys(Xte)
    # labels seen in training for each input
    order = np.argsort(ktr, kind="stable")
    ks, ys = ktr[order], ytr6[order]
    uniq, start = np.unique(ks, return_index=True)
    end = np.append(start[1:], len(ks))
    pos = np.searchsorted(uniq, kte)
    found = (pos < len(uniq)) & (uniq[np.minimum(pos, len(uniq) - 1)] == kte)
    res = {"test_rows": int(len(yte6)), "test_unique_inputs": int(len(np.unique(kte))), "tasks": {}}
    for t in (1, 2):
        y_te = (yte6 > 0).astype(np.int64) if t == 1 else yte6
        y_tr_sorted = (ys > 0).astype(np.int64) if t == 1 else ys
        cat = np.zeros(len(kte), dtype=np.int8)          # 0 unseen, 1 seen with only the same label, 2 seen with another label
        for i in np.nonzero(found)[0]:
            labs = y_tr_sorted[start[pos[i]]:end[pos[i]]]
            cat[i] = 1 if np.all(labs == y_te[i]) else 2
        names = {0: "unseen", 1: "seen_same_label", 2: "seen_other_label"}
        # an input whose own test rows carry different labels can fall in both 'seen' subsets
        _, inv = np.unique(kte, return_inverse=True)
        n_cats = np.zeros(inv.max() + 1, dtype=np.int64)
        for c in (0, 1, 2):
            n_cats += np.bincount(inv[cat == c], minlength=inv.max() + 1) > 0
        res.setdefault("inputs_in_two_subsets", {})[f"task{t}"] = int((n_cats > 1).sum())
        sub = {}
        for c, n in names.items():
            m = cat == c
            sub[n] = {"rows": int(m.sum()), "share": round(float(m.mean()), 6), "unique_inputs": int(len(np.unique(kte[m]))),
                      "rows_nsl": int((m & (ste == 0)).sum()), "rows_unsw": int((m & (ste == 1)).sum())}
        if t == 2:
            for c, n in names.items():
                sub[n]["by_family"] = {CLS6[k]: int(((cat == c) & (yte6 == k)).sum()) for k in range(6)}
        # model scores per subset (predictions regenerated and checked against the stored one-time score)
        nc = 2 if t == 1 else 6
        preds = {}
        mt = pe.mtran_dir(t, "M3", 42)
        p, _, _ = pe.mtran_predict(mt, "M3", Xte)
        stored = json.loads((mt / "sealed_test_report.json").read_text(encoding="utf-8"))["test_metrics"]["macro_f1"]
        preds["IDS-MTran"] = (p, stored)
        for a, nm in (("xgb", "XGBoost"), ("rf", "Random forest")):
            clf, rep = pe.pickle.loads((pe.BASE / f"task{t}" / "M3" / a / "model.pkl").read_bytes()), \
                json.loads((pe.BASE / f"task{t}" / "M3" / a / "sealed_test_report.json").read_text(encoding="utf-8"))
            preds[nm] = (np.asarray(clf.predict(Xte)).astype(np.int64), rep["test_metrics"]["macro_f1"])
        scores = {}
        for nm, (p, stored) in preds.items():
            got = pe.score(t, yte6, p, nc)["macro_f1"]
            if abs(got - stored) > 5e-4:
                raise RuntimeError(f"M3 task{t} {nm}: regenerated macro-F1 {got} != stored {stored}; stopping")
            scores[nm] = {"all": got}
            for c, n in names.items():
                m = cat == c
                if m.sum():
                    sc = pe.score(t, yte6[m], p[m], nc)
                    scores[nm][n] = {"macro_f1": sc["macro_f1"], "accuracy": sc["accuracy"]}
        res["tasks"][f"task{t}"] = {"subsets": sub, "scores": scores}
        log(f"  task{t}: " + "  ".join(f"{n} {sub[n]['rows']:,} ({sub[n]['share']:.1%})" for n in names.values()))
        for nm, s in scores.items():
            log(f"    {nm:14s} all {s['all']:.4f}  " + "  ".join(f"{n} {s[n]['macro_f1']:.4f}" for n in names.values() if n in s))
    save(OUT / "m3_overlap.json", res)


STAGES = {"bootstrap": stage_bootstrap, "m3overlap": stage_m3overlap}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in list(STAGES) + ["all"]:
        print(__doc__)
        sys.exit(1)
    for n in (list(STAGES) if sys.argv[1] == "all" else [sys.argv[1]]):
        t0 = time.time()
        STAGES[n]()
        log(f"{n} finished in {time.time() - t0:.0f}s")
