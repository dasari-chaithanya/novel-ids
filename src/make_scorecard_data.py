"""
One row per (model, input, task) for the model scorecard: best seed chosen by VALIDATION macro-F1 (never by test),
its sealed-test numbers and per-class F1, the mean / std over all seeds, KDDTest+ where measured, and cost.
Reads only existing result files.  -> runs/paper_extra/model_scorecard.json
"""
import json
from pathlib import Path
import numpy as np

R = Path(r"C:\IDS_task1_binary\ids_v2_framework\runs")
M2DIAG = Path(r"C:\IDS_task1_binary\m2_fp16_fused_experiment_20261022\runs\m2_bf16_fast_v2")
CLS = ["Normal", "DoS/DDoS", "Recon", "Exploits", "Backdoors", "Generic/Fuzzers"]
NAME = {"full": "IDS-MTran", "mlp": "MLP", "cnn": "CNN", "lstm_rows": "LSTM (RNN)", "transformer": "Plain Transformer",
        "no_cfe": "IDS-MTran w/o CFE", "no_pwp": "IDS-MTran w/o PwP", "single_branch": "IDS-MTran single branch",
        "lr": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost"}
GROUP = {"full": "Ours: IDS-MTran", "mlp": "Deep baseline", "cnn": "Deep baseline", "lstm_rows": "Deep baseline",
         "transformer": "Deep baseline", "no_cfe": "Ablation", "no_pwp": "Ablation", "single_branch": "Ablation",
         "lr": "Classical", "rf": "Classical", "xgb": "Classical"}
rj = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
eff = rj(R / "paper_extra" / "efficiency.json")["models"]


def summarise(t, m):
    """flat numbers from a metrics dict (Task 1 binary or Task 2 multiclass)"""
    if m is None:
        return {}
    out = {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"]}
    if t == 1:
        out.update(attack_precision=m.get("precision_malicious"), attack_recall=m.get("recall_malicious"), fpr=m.get("fpr"))
    else:
        pc = m.get("per_class", {})
        out.update({"f1_" + c: (pc[c]["f1"] if c in pc and pc[c].get("support") else None) for c in CLS})
    return out


rows = []


def add(model, inp, t, seeds):
    """seeds: list of dicts {seed, val, test(metrics), kdd(metrics or None)}"""
    seeds = [s for s in seeds if s["val"] is not None and s["test"] is not None]
    best = max(seeds, key=lambda s: s["val"])
    tf = [s["test"]["macro_f1"] for s in seeds]
    kf = [s["kdd"]["macro_f1"] for s in seeds if s.get("kdd")]
    e = eff.get(model, {}) if inp == "M1" else {}
    r = {"model": NAME[model], "group": GROUP[model], "input": inp, "task": "Task 1 (attack vs normal)" if t == 1 else "Task 2 (attack family)",
         "seeds": len(seeds), "best_seed": best["seed"], "best_val_macro_f1": round(best["val"], 6),
         "test_mean_macro_f1": round(float(np.mean(tf)), 6), "test_std_macro_f1": round(float(np.std(tf, ddof=1)), 6) if len(tf) > 1 else None,
         "kdd_mean_macro_f1": round(float(np.mean(kf)), 6) if kf else None,
         "kdd_std_macro_f1": round(float(np.std(kf, ddof=1)), 6) if len(kf) > 1 else None,
         "params": e.get("params"), "mflops_per_flow": round(e["flops_per_flow"] / 1e6, 3) if e.get("flops_per_flow") else None}
    for k, v in summarise(t, best["test"]).items():
        r["best_test_" + k] = None if v is None else round(v, 6)
    if best.get("kdd"):
        for k, v in summarise(t, best["kdd"]).items():
            r["best_kdd_" + k] = None if v is None else round(v, 6)
    rows.append(r)


# deep models on M1, 5 seeds, both tasks
for t in (1, 2):
    for v in ["full", "mlp", "cnn", "lstm_rows", "transformer", "no_cfe", "no_pwp", "single_branch"]:
        ss = []
        for s in range(42, 47):
            e = rj(R / "paper_deep" / "eval" / f"task{t}_{v}_seed{s}.json")
            ss.append({"seed": s, "val": e["validation_macro_f1"], "test": e["internal_test"], "kdd": e["kddtest"]})
        add(v, "M1", t, ss)

# IDS-MTran on M2 / M3 (one seed); validation from the checkpoint's epoch log
for t in (1, 2):
    for inp in ("M2", "M3"):
        if inp == "M2" and t == 1:
            d = M2DIAG / "train_clip_cosine_lr5e4"
        else:
            sub = "task1_binary" if t == 1 else "task2_multiclass"
            name = {"M2": "clip_cosine_lr5e4", "M3": "b1_equal25_clip_cosine_lr5e4" if t == 1 else "b1_natural_clip_cosine_lr5e4"}[inp]
            d = R / sub / inp / f"train_{name}"
        ep = [json.loads(l) for l in (d / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if '"type": "epoch"' in l]
        val = max(e["macro_f1"] for e in ep)              # the selected (best-validation) epoch's score
        add("full", inp, t, [{"seed": 42, "val": val, "test": rj(d / "sealed_test_report.json")["test_metrics"], "kdd": None}])

# classical models, all inputs
for t in (1, 2):
    for inp in ("M1", "M2", "M3"):
        for a in ("lr", "rf", "xgb"):
            ss = []
            for s in range(42, 47):
                d = R / "baselines" / f"task{t}" / inp / a if s == 42 else R / "paper_experiments" / "tree_seeds" / f"task{t}" / inp / f"{a}_seed{s}"
                p = d / "sealed_test_report.json"
                if not p.exists():
                    continue
                rep = rj(p)
                kp = R / "paper_experiments" / "kddtest" / f"task{t}_{a}_seed{s}.json"
                ss.append({"seed": s, "val": rep["validation_metrics"]["macro_f1"], "test": rep["test_metrics"],
                           "kdd": rj(kp)["metrics"]["full"] if inp == "M1" and kp.exists() else None})
            add(a, inp, t, ss)

out = R / "paper_extra" / "model_scorecard.json"
out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
print(len(rows), "rows ->", out)
for r in rows:
    print(f"{r['input']} {r['task'][:6]} {r['model']:24s} seeds {r['seeds']} best {r['best_seed']} val {r['best_val_macro_f1']:.4f} "
          f"test(best) {r['best_test_macro_f1']:.4f} mean {r['test_mean_macro_f1']:.4f} kdd {r['kdd_mean_macro_f1']}")
