"""
Paper experiment: classical baselines on the exact Gate 2D partitions and model inputs used by IDS-MTran.

  python baselines.py --task 1 --model M1 --algo rf          (fit on train, score validation, then one-time sealed test)

Inputs are the same tensors the deep models see, flattened: M1 144 cells, M2 225 cells, M3 the 12 harmonised features
(the B1 input). Labels: Task 1 = stored binary y; Task 2 = SHA-pinned 6-class sidecars (train/val) and, at test time
only, labels recovered from row_id + raw files, exactly as ids_v2_sealed_test_mc.py does.

Hyperparameters are fixed in HP below and were declared before any result was seen; nothing is tuned. The only
data-driven choice is XGBoost's early stopping, which watches the validation set (never the test set). Every run
writes to runs/baselines/task<k>/<model>/<algo>/ and refuses to evaluate the sealed test twice. Natural class
prevalence for every model (including M3, whose deep Task 1 model used the equal25 sampler).
"""
from __future__ import annotations
import argparse, json, pickle, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids_v2_train import DATA, FRAMEWORK, sha256, metrics as metrics_bin  # noqa: E402
import ids_v2_train_mc as mc  # noqa: E402
from ids_v2_train_m3 import load_m3  # noqa: E402
from audit_task2_labels import load_raw_labels  # noqa: E402

SEED = 42
TEST = {"M1": ("m1_test.npz", "9e7f9f59eb73175e12d14a3ebca23f7729e14527d42ff09f74c232e7d403b46b"),
        "M2": ("m2_test.npz", "80e4aef027b0989eab401a5b4f88e54f14e9da50168db1e14d295f1c31896711"),
        "M3": ("m3_test.npz", "e35d99dd649bd7c40ac5194b93bc277ad1dd89cd922380055a45eabe48badb28")}
HP = {
    "lr":  {"C": 1.0, "max_iter": 300, "solver": "lbfgs"},
    "rf":  {"n_estimators": 100, "max_features": "sqrt", "min_samples_leaf": 1, "max_samples_large": 0.25, "n_jobs": 12},
    "xgb": {"n_estimators": 1000, "max_depth": 8, "learning_rate": 0.1, "subsample": 0.8, "colsample_bytree": 0.8,
            "tree_method": "hist", "device": "cuda", "early_stopping_rounds": 30, "max_bin": 256},
}
NAMES = {"lr": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost"}


def flat(X):
    return np.ascontiguousarray(X.reshape(len(X), -1), dtype=np.float32)


def load(model, part):
    X, M, y6, src, fsha, ysha = mc.load_partition(model, part, mc.SPECS[model])
    return flat(X), y6, src, {"data_sha256": fsha, "labels_sha256": ysha}


def load_test(model):
    name, want = TEST[model]
    path = DATA / name
    got = sha256(path)
    if got != want:
        raise RuntimeError(f"Test SHA-256 mismatch for {name}; refusing.")
    with np.load(path, allow_pickle=False) as z:
        rid = z["row_id"]
    if model == "M3":
        X, M, ybin, src = load_m3(path)
    else:
        with np.load(path, allow_pickle=False) as z:
            X = np.ascontiguousarray(z["X"], dtype=np.float32); ybin = np.asarray(z["y"], dtype=np.int64)
        src = np.full(len(ybin), 0 if model == "M1" else 1, dtype=np.int8)
    lab = load_raw_labels()
    y6 = np.array([lab[r.decode()] for r in rid], dtype=np.int64)
    if not np.all((y6 == 0) == (ybin == 0)):
        raise RuntimeError("Recovered test labels disagree with binary y; refusing.")
    return flat(X), y6, src, got


def build(algo, task, n_classes, n_train):
    hp = HP[algo]
    if algo == "lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=hp["C"], max_iter=hp["max_iter"], solver=hp["solver"], random_state=SEED)
    if algo == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=hp["n_estimators"], max_features=hp["max_features"],
                                      min_samples_leaf=hp["min_samples_leaf"], n_jobs=hp["n_jobs"], random_state=SEED,
                                      max_samples=hp["max_samples_large"] if n_train > 500_000 else None)
    import xgboost as xgb
    kw = {k: v for k, v in hp.items()}
    obj = {"objective": "binary:logistic", "eval_metric": "logloss"} if n_classes == 2 else \
          {"objective": "multi:softprob", "num_class": n_classes, "eval_metric": "mlogloss"}
    return xgb.XGBClassifier(random_state=SEED, **kw, **obj)


def score(task, y6, pred, src, n_classes):
    if task == 1:
        y = (y6 > 0).astype(np.int64)
        f = lambda a, b: metrics_bin(a, b)
    else:
        y = y6
        f = lambda a, b: mc.metrics_mc(a, b, n_classes)
    out = f(y, pred)
    if len(np.unique(src)) > 1:
        for code, name in ((0, "nsl"), (1, "unsw")):
            s = src == code
            out[name] = {"rows": int(s.sum()), **f(y[s], pred[s])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, choices=[1, 2], required=True)
    ap.add_argument("--model", choices=sorted(TEST), required=True)
    ap.add_argument("--algo", choices=sorted(HP), required=True)
    ap.add_argument("--no-test", action="store_true", help="fit + validation only")
    a = ap.parse_args()
    n_classes = 2 if a.task == 1 else mc.SPECS[a.model]["n_classes"]
    out_dir = FRAMEWORK / "runs" / "baselines" / f"task{a.task}" / a.model / a.algo
    out_dir.mkdir(parents=True, exist_ok=True)
    fit_path, test_path = out_dir / "fit_report.json", out_dir / "sealed_test_report.json"
    if test_path.exists():
        raise FileExistsError(f"Sealed test already evaluated: {test_path}")

    if fit_path.exists() and (out_dir / "model.pkl").exists():
        clf = pickle.loads((out_dir / "model.pkl").read_bytes())
        fit_rep = json.loads(fit_path.read_text(encoding="utf-8"))
        print(f"[baseline] reusing fitted model from {out_dir}", flush=True)
    else:
        t0 = time.time()
        Xtr, ytr6, _, ids_tr = load(a.model, "train")
        Xva, yva6, sva, ids_va = load(a.model, "val")
        ytr = (ytr6 > 0).astype(np.int64) if a.task == 1 else ytr6
        yva = (yva6 > 0).astype(np.int64) if a.task == 1 else yva6
        print(f"[baseline] task{a.task} {a.model} {a.algo}: train {Xtr.shape} val {Xva.shape} loaded in {time.time() - t0:.0f}s", flush=True)
        clf = build(a.algo, a.task, n_classes, len(ytr))
        t1 = time.time()
        if a.algo == "xgb":
            clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        else:
            clf.fit(Xtr, ytr)
        fit_s = time.time() - t1
        del Xtr
        t2 = time.time()
        pva = clf.predict(Xva)
        pred_s = time.time() - t2
        fit_rep = {"task": a.task, "model": a.model, "algo": a.algo, "name": NAMES[a.algo], "seed": SEED,
                   "hyperparameters": HP[a.algo], "input": "flattened Gate 2D tensor" + (" (12 harmonised features, B1)" if a.model == "M3" else ""),
                   "sampling": "natural prevalence", "n_classes": n_classes, "train_rows": int(len(ytr)),
                   "train_identity": ids_tr, "val_identity": ids_va, "fit_seconds": round(fit_s, 1),
                   "val_predict_rows_per_s": round(len(yva) / max(pred_s, 1e-9)),
                   "best_iteration": int(getattr(clf, "best_iteration", -1) or -1) if a.algo == "xgb" else None,
                   "validation_metrics": score(a.task, yva6, np.asarray(pva).astype(np.int64), sva, n_classes)}
        (out_dir / "model.pkl").write_bytes(pickle.dumps(clf))
        fit_path.write_text(json.dumps(fit_rep, indent=1), encoding="utf-8")
        print(f"[baseline] fit {fit_s:.0f}s  val macro-F1 {fit_rep['validation_metrics']['macro_f1']}", flush=True)
    if a.no_test:
        return
    Xte, yte6, ste, tsha = load_test(a.model)
    t3 = time.time()
    pte = np.asarray(clf.predict(Xte)).astype(np.int64)
    rep = {**{k: fit_rep[k] for k in ("task", "model", "algo", "name", "seed", "hyperparameters", "input", "sampling", "n_classes")},
           "phase": "sealed_test_one_time", "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "test_path": str(DATA / TEST[a.model][0]), "test_sha256": tsha, "test_rows": int(len(yte6)),
           "test_labels": "binary y (Task 1) / recovered from row_id + raw files (Task 2)", "decision_rule": "predict() default",
           "fit_seconds": fit_rep["fit_seconds"], "test_predict_rows_per_s": round(len(yte6) / max(time.time() - t3, 1e-9)),
           "validation_metrics": fit_rep["validation_metrics"], "test_metrics": score(a.task, yte6, pte, ste, n_classes)}
    with test_path.open("x", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(f"[baseline] SEALED TEST macro-F1 {rep['test_metrics']['macro_f1']}  REPORT={test_path}", flush=True)


if __name__ == "__main__":
    main()
