"""
IDS-MTran paper experiments: one runner, independent resumable stages.

  python paper_experiments.py preflight            input checks only, no training (run this first)
  python paper_experiments.py leakage              Stage 1  random vs duplicate-safe split, XGBoost, train+val rows only
  python paper_experiments.py conflict             Stage 2  identical-input conflict analysis, validation rows only
  python paper_experiments.py seeds                Stage 3  XGBoost + random forest, seeds 43-46 (seed 42 = existing baselines)
  python paper_experiments.py kddtest              Stage 4  frozen M1 models on the official KDDTest+ file (needs Stage 3)
  python paper_experiments.py matched              Stage 5  M3 binary trees trained with the equal25 stratum balance
  python paper_experiments.py report               CSV tables + experiment_audit.md from whatever has finished
  python paper_experiments.py all                  preflight, 1-5, report

Rules enforced here
  * The sealed Gate 2D test files are opened read-only, SHA-256-checked, and never re-split or written. Stages 1 and 2
    never read them. Stages 3 and 5 evaluate each new, pre-declared configuration on them exactly once (refuses a
    second time). Nothing is selected by test results; every seed is reported.
  * Each unit of work writes its own JSON under runs/paper_experiments/<stage>/ and is skipped when that file exists,
    so any stage can be stopped and re-run. Nothing outside runs/paper_experiments/ is written.
  * Hyperparameters are the fixed baseline settings (baselines.HP); XGBoost early-stops on a validation split only.
"""
from __future__ import annotations
import hashlib, json, pickle, platform, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids_v2_train import DATA, FRAMEWORK, sha256, metrics as metrics_bin, arch  # noqa: E402
import ids_v2_train_mc as mc  # noqa: E402
import baselines as bl  # noqa: E402

OUT = FRAMEWORK / "runs" / "paper_experiments"
BASE = FRAMEWORK / "runs" / "baselines"
RAW_NSL = Path(r"D:\AI_projects\cyber\IDS\cross_dataset\data\raw\NSL-KDD")
WEB = Path(r"D:\AI_projects\cyber\IDS\ids-mtran-web\backend")
CLASSES = ["Normal", "DoS/DDoS", "Recon", "Exploits", "Backdoors", "Generic/Fuzzers"]
EXPECTED_ROWS = {("M1", "train"): 100758, ("M1", "val"): 12641, ("M2", "train"): 2031909, ("M2", "val"): 253105,
                 ("M3", "train"): 2132667, ("M3", "val"): 265746}
SPLIT_SEEDS = [101, 102, 103]          # Stage 1 development re-splits
TREE_SEEDS = [42, 43, 44, 45, 46]      # Stage 3/5; 42 already exists in runs/baselines
NEW_SEEDS = [43, 44, 45, 46]


# ---------------------------------------------------------------------------------------------- helpers
def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "paper_experiments.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(path)


def done(path: Path):
    if path.exists():
        log(f"  skip (exists) {path.relative_to(OUT)}")
        return True
    return False


def row_keys(X):
    """Exact identity of a model input: 16-byte BLAKE2b of the row's float32 bytes."""
    X = np.ascontiguousarray(X.reshape(len(X), -1), dtype=np.float32)
    b = X.view(np.uint8).reshape(len(X), -1)
    return np.array([hashlib.blake2b(r.tobytes(), digest_size=16).digest() for r in b], dtype="S16")


def score(task, y6, pred, n_classes, src=None):
    if task == 1:
        out = metrics_bin((y6 > 0).astype(np.int64), pred)
    else:
        out = mc.metrics_mc(y6, pred, n_classes)
    if src is not None and len(np.unique(src)) > 1:
        for code, name in ((0, "nsl"), (1, "unsw")):
            s = src == code
            out[name] = score(task, y6[s], pred[s], n_classes)
    return out


def target(task, y6):
    return (y6 > 0).astype(np.int64) if task == 1 else y6


def build_tree(algo, task, n_classes, n_train, seed):
    old = bl.SEED
    bl.SEED = seed                     # bl.build reads the module seed
    try:
        return bl.build(algo, task, n_classes, n_train)
    finally:
        bl.SEED = old


def fit_tree(clf, algo, Xtr, ytr, Xva, yva, w=None):
    t0 = time.time()
    if algo == "xgb":
        clf.fit(Xtr, ytr, sample_weight=w, eval_set=[(Xva, yva)], verbose=False)
    else:
        clf.fit(Xtr, ytr, sample_weight=w)
    return time.time() - t0


def predict(clf, X):
    t0 = time.time()
    p = np.asarray(clf.predict(X)).astype(np.int64)
    return p, len(X) / max(time.time() - t0, 1e-9)


_CACHE = {}


def partition(model, part):
    key = (model, part)
    if key not in _CACHE:
        X, y6, src, ids = bl.load(model, part)
        if len(y6) != EXPECTED_ROWS[key]:
            raise RuntimeError(f"{model}/{part}: {len(y6)} rows, expected {EXPECTED_ROWS[key]}")
        with np.load(DATA / mc.SPECS[model][part][0], allow_pickle=False) as z:
            rid = z["row_id"]
        _CACHE.clear() if len(_CACHE) > 2 else None
        _CACHE[key] = (X, y6, src, rid, ids)
    return _CACHE[key]


def n_classes_of(task, model):
    return 2 if task == 1 else mc.SPECS[model]["n_classes"]


# ---------------------------------------------------------------------------------------------- IDS-MTran inference
def mtran_predict(run_dir: Path, model, X, M=None):
    """Argmax predictions of a frozen best.pt, evaluated as in training (BF16 autocast, batch 1024 on CUDA)."""
    import torch
    import torch.nn.functional as F
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    ident = best["identity"]
    ncls = ident.get("n_classes", 2)
    mask_mode = ident.get("mask_mode") or "ones"
    side = {"M1": 12, "M2": 15, "M3": 9}[model]
    in_ch = 2 if (model == "M3" and mask_mode == "mask") else 1
    net = arch.IDSMTranBinary(side=side, in_channels=in_ch, n_classes=ncls)
    net.load_state_dict(best["model"], strict=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net.to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + 1024], dtype=np.float32)).to(dev)
            if model == "M3":
                xb = F.pad(xb.reshape(len(xb), -1), (0, 81 - 12)).view(-1, 1, 9, 9)
                mb = None
                if in_ch == 2:
                    mb = F.pad(torch.from_numpy(np.ascontiguousarray(M[i:i + 1024])).float().to(dev), (0, 69)).view(-1, 1, 9, 9)
            else:
                xb = xb.reshape(-1, 1, side, side)
                mb = None
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out.append(net(xb, mb).float().argmax(1).cpu().numpy())
    return np.concatenate(out), int(best["epoch"]), ident


def mtran_dir(task, model, seed):
    sub = "task1_binary" if task == 1 else "task2_multiclass"
    if model == "M2" and task == 1:
        return Path(r"C:\IDS_task1_binary\m2_fp16_fused_experiment_20261022\runs\m2_bf16_fast_v2\train_clip_cosine_lr5e4")
    name = {"M1": "clip_cosine_lr5e4", "M2": "clip_cosine_lr5e4",
            "M3": "b1_equal25_clip_cosine_lr5e4" if task == 1 else "b1_natural_clip_cosine_lr5e4"}[model]
    if seed != 42:
        name += f"_seed{seed}"
    return FRAMEWORK / "runs" / sub / model / f"train_{name}"


# ---------------------------------------------------------------------------------------------- preflight
def stage_preflight():
    log("PREFLIGHT: input checks (no training)")
    rep = {"python": sys.version.split()[0], "platform": platform.platform(), "partitions": {}, "checks": []}
    import sklearn, xgboost
    rep["libraries"] = {"numpy": np.__version__, "sklearn": sklearn.__version__, "xgboost": xgboost.__version__}
    ok = True
    for model in ("M1", "M2", "M3"):
        for part in ("train", "val"):
            X, y6, src, rid, ids = partition(model, part)
            rep["partitions"][f"{model}_{part}"] = {"rows": int(len(y6)), "cells": int(X.shape[1]), **ids,
                                                    "class_counts": {CLASSES[k]: int(v) for k, v in zip(*np.unique(y6, return_counts=True))}}
            log(f"  {model}/{part}: {len(y6):,} rows x {X.shape[1]} cells, SHA + label sidecar OK")
        _CACHE.clear()
    # M3 partitions are exactly M1 + M2 (checked by row_id)
    for part in ("train", "val"):
        ids = {}
        for m in ("M1", "M2", "M3"):
            with np.load(DATA / mc.SPECS[m][part][0], allow_pickle=False) as z:
                ids[m] = set(z["row_id"].tolist())
        same = ids["M3"] == (ids["M1"] | ids["M2"])
        rep["checks"].append({"check": f"M3 {part} row_ids == M1 {part} + M2 {part}", "pass": same})
        ok &= same
        log(f"  M3 {part} = M1 + M2 by row_id: {same}")
    # sealed tests: hash only
    for m, (name, want) in bl.TEST.items():
        got = sha256(DATA / name)
        rep["checks"].append({"check": f"sealed test {name} SHA-256 matches manifest", "pass": got == want, "sha256": got})
        ok &= got == want
        log(f"  sealed test {name}: SHA match {got == want} (hash only; not loaded)")
    # KDDTest+ and the console encoder
    kt = RAW_NSL / "KDDTest+.txt"
    pre = _gate2d()
    src, tokens, labels, _, notes = pre.read(kt.read_text(encoding="utf-8"))
    unmapped = sum(v is None for v in labels)
    rep["kddtest"] = {"path": str(kt), "sha256": sha256(kt), "rows": len(tokens), "unmapped_labels": unmapped,
                      "encoder": str(WEB / "app" / "gate2d.py"), "encoder_parity": _parity_status()}
    rep["checks"].append({"check": "KDDTest+ every label maps to the V2 taxonomy", "pass": unmapped == 0})
    ok &= unmapped == 0 and src == "nsl"
    log(f"  KDDTest+: {len(tokens):,} rows, unmapped labels {unmapped}, encoder parity {rep['kddtest']['encoder_parity']}")
    # frozen checkpoints present
    missing = [str(mtran_dir(t, "M1", s)) for t in (1, 2) for s in TREE_SEEDS if not (mtran_dir(t, "M1", s) / "best.pt").exists()]
    rep["checks"].append({"check": "M1 IDS-MTran checkpoints for seeds 42-46, both tasks", "pass": not missing, "missing": missing})
    ok &= not missing
    base_missing = [f"task{t}/{m}/{a}" for t in (1, 2) for m in ("M1", "M2", "M3") for a in ("xgb", "rf")
                    if not (BASE / f"task{t}" / m / a / "model.pkl").exists()]
    rep["checks"].append({"check": "seed-42 tree baselines present", "pass": not base_missing, "missing": base_missing})
    ok &= not base_missing
    rep["all_pass"] = bool(ok)
    save(OUT / "preflight.json", rep)
    log(f"PREFLIGHT {'PASS' if ok else 'FAIL'}  -> {OUT / 'preflight.json'}")
    if not ok:
        raise SystemExit("preflight failed; fix the reported check before running any stage")


def _gate2d():
    sys.path.insert(0, str(WEB))
    from app.gate2d import Gate2D
    return Gate2D(WEB / "models" / "gate2d_params.json")


def _parity_status():
    p = WEB / "data" / "reports" / "parity_report.json"
    return json.loads(p.read_text(encoding="utf-8")).get("tensor_parity") if p.exists() else "not run"


# ---------------------------------------------------------------------------------------------- stage 1 leakage
def stage_leakage():
    log("STAGE 1: random vs duplicate-safe split (train+val rows only; sealed test not read)")
    for model in ("M1", "M3", "M2"):
        Xa, ya, sa, ra, _ = partition(model, "train")
        Xb, yb, sb, rb, _ = partition(model, "val")
        X = np.concatenate([Xa, Xb]); y6 = np.concatenate([ya, yb]); src = np.concatenate([sa, sb])
        del Xa, Xb
        _CACHE.clear()
        t0 = time.time()
        keys = row_keys(X)
        uk, inv = np.unique(keys, return_inverse=True)
        log(f"  {model}: pool {len(y6):,} rows, {len(uk):,} distinct inputs ({time.time() - t0:.0f}s to hash)")
        for split_seed in SPLIT_SEEDS:
            rng = np.random.default_rng(split_seed)
            parts = {}
            u = rng.random(len(y6))
            parts["random"] = np.where(u < 0.8, 0, np.where(u < 0.9, 1, 2))
            g = rng.random(len(uk))[inv]
            parts["group"] = np.where(g < 0.8, 0, np.where(g < 0.9, 1, 2))
            for split, pa in parts.items():
                tr, va, te = (np.nonzero(pa == k)[0] for k in (0, 1, 2))
                train_keys = set(keys[tr].tolist())
                key_lab = set(zip(keys[tr].tolist(), y6[tr].tolist()))
                in_train = np.array([k in train_keys for k in keys[te].tolist()])
                same_lab = np.array([(k, l) in key_lab for k, l in zip(keys[te].tolist(), y6[te].tolist())])
                overlap = {"dev_test_rows": int(len(te)), "rows_with_input_seen_in_train": int(in_train.sum()),
                           "share_input_seen": round(float(in_train.mean()), 6),
                           "rows_with_input_and_label_seen_in_train": int(same_lab.sum())}
                for task in (1, 2):
                    out = OUT / "leakage" / f"{model}_task{task}_{split}_s{split_seed}.json"
                    if done(out):
                        continue
                    nc = n_classes_of(task, model)
                    clf = build_tree("xgb", task, nc, len(tr), 42)
                    fit_s = fit_tree(clf, "xgb", X[tr], target(task, y6[tr]), X[va], target(task, y6[va]))
                    p, rps = predict(clf, X[te])
                    m_all = score(task, y6[te], p, nc, src[te])
                    m_unseen = score(task, y6[te][~in_train], p[~in_train], nc) if (~in_train).sum() > 0 else None
                    save(out, {"model": model, "task": task, "split": split, "split_seed": split_seed, "algo": "xgb",
                               "tree_seed": 42, "hyperparameters": bl.HP["xgb"], "rows": {"train": int(len(tr)), "val": int(len(va)), "dev_test": int(len(te))},
                               "overlap": overlap, "fit_seconds": round(fit_s, 1), "predict_rows_per_s": round(rps),
                               "best_iteration": int(getattr(clf, "best_iteration", -1) or -1),
                               "dev_test_metrics": m_all, "dev_test_metrics_unseen_inputs_only": m_unseen})
                    log(f"  {model} task{task} {split:6s} seed {split_seed}: macro-F1 {m_all['macro_f1']}  "
                        f"seen-input share {overlap['share_input_seen']:.3f}  fit {fit_s:.0f}s")
        del X


# ---------------------------------------------------------------------------------------------- stage 2 conflicts
def stage_conflict():
    log("STAGE 2: identical-input conflict analysis (validation rows only; diagnostic)")
    keysets = {}
    for model in ("M2", "M3"):
        Xtr, ytr, str_, rtr, _ = partition(model, "train")
        Xva, yva, sva, rva, _ = partition(model, "val")
        ktr, kva = row_keys(Xtr), row_keys(Xva)
        allk = np.concatenate([ktr, kva]); ally = np.concatenate([ytr, yva])
        order = np.argsort(allk, kind="stable")
        sk, sy = allk[order], ally[order]
        bounds = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1], True])
        conflict_keys = set()
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a > 1 and sy[a:b].min() != sy[a:b].max():
                conflict_keys.add(sk[a])
        c_tr = np.array([k in conflict_keys for k in ktr.tolist()])
        c_va = np.array([k in conflict_keys for k in kva.tolist()])
        keysets[model] = {"rid_val": rva, "conflict_val": c_va, "y_val": yva, "src_val": sva}
        log(f"  {model}: {len(conflict_keys):,} conflicting inputs over train+val; "
            f"{int(c_tr.sum()):,} train rows, {int(c_va.sum()):,} val rows inside them")
        nc = 6
        subsets = {"all": np.ones(len(yva), bool), "clean": ~c_va, "conflicting": c_va}
        unsw = sva == 1
        if model == "M3":                       # compare on UNSW rows; NSL rows are reported by source too
            subsets = {"all": np.ones(len(yva), bool), "clean": ~c_va, "conflicting": c_va,
                       "unsw_all": unsw, "unsw_clean": unsw & ~c_va, "unsw_conflicting": unsw & c_va}
        preds = {}
        # frozen models: seed-42 XGBoost baseline and IDS-MTran Task 2
        preds["xgb_full_train"] = np.asarray(pickle.loads((BASE / "task2" / model / "xgb" / "model.pkl").read_bytes()).predict(Xva)).astype(np.int64)
        preds["idsmtran_full_train"], _, _ = mtran_predict(mtran_dir(2, model, 42), model, Xva)
        # diagnostic retrain: XGBoost without the conflicting groups in training
        out_pkl = OUT / "conflict" / f"{model}_xgb_no_conflict_train.pkl"
        if out_pkl.exists():
            clf = pickle.loads(out_pkl.read_bytes())
        else:
            clf = build_tree("xgb", 2, nc, int((~c_tr).sum()), 42)
            fit_tree(clf, "xgb", Xtr[~c_tr], ytr[~c_tr], Xva[~c_va], yva[~c_va])
            out_pkl.parent.mkdir(parents=True, exist_ok=True)
            out_pkl.write_bytes(pickle.dumps(clf))
        preds["xgb_clean_train"] = np.asarray(clf.predict(Xva)).astype(np.int64)
        res = {"model": model, "partition": "validation", "conflict_definition": "identical model input carrying >1 class label across train+val",
               "conflicting_inputs": len(conflict_keys), "train_rows_in_conflict": int(c_tr.sum()), "val_rows_in_conflict": int(c_va.sum()),
               "results": {}}
        for pname, p in preds.items():
            res["results"][pname] = {sname: (mc.metrics_mc(yva[s], p[s], nc) if s.sum() else None) for sname, s in subsets.items()}
        save(OUT / "conflict" / f"{model}_conflict_analysis.json", res)
        log(f"  {model}: macro-F1 all/clean/conflicting (XGB full train) = "
            + " / ".join(str(res["results"]["xgb_full_train"][k]["macro_f1"]) for k in ("all", "clean", "conflicting")))
        del Xtr, Xva
        _CACHE.clear()
    # native vs harmonised: UNSW validation rows conflicting under M3 but not under M2
    m2, m3 = keysets["M2"], keysets["M3"]
    pos = {r: i for i, r in enumerate(m2["rid_val"].tolist())}
    u = np.nonzero(m3["src_val"] == 1)[0]
    idx2 = np.array([pos[r] for r in m3["rid_val"][u].tolist()])
    c2, c3, yy = m2["conflict_val"][idx2], m3["conflict_val"][u], m3["y_val"][u]
    harm = {"unsw_val_rows": int(len(u)), "conflict_native_M2": int(c2.sum()), "conflict_M3": int(c3.sum()),
            "conflict_in_M3_only (added by harmonisation)": int((c3 & ~c2).sum()),
            "conflict_in_M2_only (resolved by harmonisation)": int((c2 & ~c3).sum()),
            "added_by_class": {CLASSES[k]: int(((c3 & ~c2) & (yy == k)).sum()) for k in range(6)},
            "native_by_class": {CLASSES[k]: int((c2 & (yy == k)).sum()) for k in range(6)}}
    save(OUT / "conflict" / "native_vs_harmonised.json", harm)
    log(f"  harmonisation: native M2 conflicts {harm['conflict_native_M2']:,}, M3 {harm['conflict_M3']:,}, "
        f"added by harmonisation {harm['conflict_in_M3_only (added by harmonisation)']:,}")


# ---------------------------------------------------------------------------------------------- stage 3 tree seeds
def stage_seeds():
    log("STAGE 3: XGBoost + random forest, seeds 43-46 (seed 42 reused from runs/baselines)")
    for task in (1, 2):
        for model in ("M1", "M3", "M2"):
            pending = [(a, s) for a in ("xgb", "rf") for s in NEW_SEEDS
                       if not (OUT / "tree_seeds" / f"task{task}" / model / f"{a}_seed{s}" / "sealed_test_report.json").exists()]
            if not pending:
                log(f"  task{task} {model}: all seeds done")
                continue
            Xtr, ytr6, _, _, ids_tr = partition(model, "train")
            Xva, yva6, sva, _, ids_va = partition(model, "val")
            Xte, yte6, ste, tsha = bl.load_test(model)
            nc = n_classes_of(task, model)
            for algo, seed in pending:
                d = OUT / "tree_seeds" / f"task{task}" / model / f"{algo}_seed{seed}"
                clf = build_tree(algo, task, nc, len(ytr6), seed)
                fit_s = fit_tree(clf, algo, Xtr, target(task, ytr6), Xva, target(task, yva6))
                pva, _ = predict(clf, Xva)
                pte, rps = predict(clf, Xte)
                d.mkdir(parents=True, exist_ok=True)
                rep = {"task": task, "model": model, "algo": algo, "seed": seed, "hyperparameters": bl.HP[algo],
                       "sampling": "natural prevalence", "train_identity": ids_tr, "val_identity": ids_va,
                       "test_sha256": tsha, "phase": "sealed_test_one_time", "fit_seconds": round(fit_s, 1),
                       "test_predict_rows_per_s": round(rps), "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "validation_metrics": score(task, yva6, pva, nc, sva), "test_metrics": score(task, yte6, pte, nc, ste)}
                (d / "model.pkl").write_bytes(pickle.dumps(clf))
                with (d / "sealed_test_report.json").open("x", encoding="utf-8") as f:
                    json.dump(rep, f, indent=1)
                log(f"  task{task} {model} {algo} seed {seed}: val {rep['validation_metrics']['macro_f1']}  "
                    f"test {rep['test_metrics']['macro_f1']}  fit {fit_s:.0f}s")
            del Xtr, Xva, Xte
            _CACHE.clear()


# ---------------------------------------------------------------------------------------------- stage 4 KDDTest+
def stage_kddtest():
    log("STAGE 4: frozen M1 models on the official KDDTest+")
    kt = RAW_NSL / "KDDTest+.txt"
    pre = _gate2d()
    src, tokens, labels, _, _ = pre.read(kt.read_text(encoding="utf-8"))
    inputs, _, ok, notes = pre.transform(src, tokens)
    if not ok.all():
        raise RuntimeError(f"{(~ok).sum()} KDDTest+ rows failed to encode: {notes[:3]}")
    X = inputs["M1"]
    y6 = np.array(labels, dtype=np.int64)
    unseen_cat = sum(1 for _, n in notes if n.startswith("unseen"))
    # duplicates against KDDTrain+ (whole file) and against the M1 training partition
    train_lines = [l for l in (RAW_NSL / "KDDTrain+.txt").read_text(encoding="utf-8").split("\n") if l]
    feat = lambda toks: ",".join(toks[:41])
    all_feat = {}
    for i, l in enumerate(train_lines):
        t = l.split(",")
        all_feat.setdefault(feat(t), set()).add(pre.nsl_map.get(t[41].strip().lower()))
    with np.load(DATA / "m1_train.npz", allow_pickle=False) as z:
        tr_lines = {int(r.decode().rsplit("_", 1)[1]) for r in z["row_id"]}
    m1_feat = {feat(train_lines[i - 1].split(",")) for i in tr_lines}
    dup_any = np.array([feat(t) in all_feat for t in tokens])
    dup_label = np.array([feat(t) in all_feat and y in all_feat[feat(t)] for t, y in zip(tokens, y6.tolist())])
    dup_m1 = np.array([feat(t) in m1_feat for t in tokens])
    dups = {"rows": len(tokens), "feature_match_in_KDDTrain+": int(dup_any.sum()),
            "feature_and_label_match_in_KDDTrain+": int(dup_label.sum()),
            "feature_match_in_M1_train_partition": int(dup_m1.sum()),
            "share_feature_match_KDDTrain+": round(float(dup_any.mean()), 6),
            "rows_with_unseen_categories": unseen_cat,
            "class_counts": {CLASSES[k]: int((y6 == k).sum()) for k in range(4)}}
    save(OUT / "kddtest" / "duplicates.json", dups)
    log(f"  KDDTest+ {len(tokens):,} rows; {dups['feature_match_in_KDDTrain+']:,} feature-duplicate KDDTrain+ rows; "
        f"{unseen_cat} rows with unseen categories")
    models = []
    for task in (1, 2):
        for s in TREE_SEEDS:
            models.append(("idsmtran", task, s, mtran_dir(task, "M1", s)))
            for a in ("xgb", "rf"):
                models.append((a, task, s, (BASE / f"task{task}" / "M1" / a) if s == 42 else
                               (OUT / "tree_seeds" / f"task{task}" / "M1" / f"{a}_seed{s}")))
        models.append(("lr", task, 42, BASE / f"task{task}" / "M1" / "lr"))
    for algo, task, s, d in models:
        out = OUT / "kddtest" / f"task{task}_{algo}_seed{s}.json"
        if done(out):
            continue
        nc = n_classes_of(task, "M1")
        if algo == "idsmtran":
            p, epoch, _ = mtran_predict(d, "M1", X.reshape(-1, 1, 12, 12))
        else:
            if not (d / "model.pkl").exists():
                log(f"  missing {d} (run Stage 3 first); skipping")
                continue
            p = np.asarray(pickle.loads((d / "model.pkl").read_bytes()).predict(X)).astype(np.int64)
        m = {"full": score(task, y6, p, nc), "unseen_inputs_only": score(task, y6[~dup_any], p[~dup_any], nc),
             "duplicate_inputs_only": score(task, y6[dup_any], p[dup_any], nc) if dup_any.any() else None}
        save(out, {"task": task, "algo": algo, "seed": s, "model_dir": str(d), "kddtest_sha256": sha256(kt),
                   "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"), "metrics": m})
        log(f"  task{task} {algo} seed {s}: KDDTest+ macro-F1 {m['full']['macro_f1']}  (unseen-only {m['unseen_inputs_only']['macro_f1']})")


# ---------------------------------------------------------------------------------------------- stage 5 matched sampler
def stage_matched():
    log("STAGE 5: M3 binary trees with the equal25 stratum balance (sample weights)")
    Xtr, ytr6, str_, _, ids_tr = partition("M3", "train")
    Xva, yva6, sva, _, _ = partition("M3", "val")
    ybin = (ytr6 > 0).astype(np.int64)
    stratum = str_.astype(np.int64) * 2 + ybin           # (source, label): 4 strata
    counts = np.bincount(stratum, minlength=4)
    w = (0.25 / counts[stratum]) * len(ybin)            # each stratum carries 25% of the total weight
    Xte, yte6, ste, tsha = bl.load_test("M3")
    for algo in ("xgb", "rf"):
        for seed in TREE_SEEDS:
            d = OUT / "matched_sampler" / f"{algo}_seed{seed}"
            if (d / "sealed_test_report.json").exists():
                log(f"  skip (exists) {d.relative_to(OUT)}")
                continue
            clf = build_tree(algo, 1, 2, len(ybin), seed)
            fit_s = fit_tree(clf, algo, Xtr, ybin, Xva, (yva6 > 0).astype(np.int64), w=w)
            pva, _ = predict(clf, Xva)
            pte, rps = predict(clf, Xte)
            d.mkdir(parents=True, exist_ok=True)
            rep = {"task": 1, "model": "M3", "algo": algo, "seed": seed, "hyperparameters": bl.HP[algo],
                   "sampling": "equal25 stratum balance via sample weights (source x label, 25% each)",
                   "stratum_counts": counts.tolist(), "train_identity": ids_tr, "test_sha256": tsha,
                   "phase": "sealed_test_one_time", "fit_seconds": round(fit_s, 1), "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "validation_metrics": score(1, yva6, pva, 2, sva), "test_metrics": score(1, yte6, pte, 2, ste)}
            (d / "model.pkl").write_bytes(pickle.dumps(clf))
            with (d / "sealed_test_report.json").open("x", encoding="utf-8") as f:
                json.dump(rep, f, indent=1)
            log(f"  {algo} seed {seed}: test macro-F1 {rep['test_metrics']['macro_f1']}  "
                f"UNSW precision {rep['test_metrics']['unsw']['precision_malicious']}")


# ---------------------------------------------------------------------------------------------- report
def _rows(pattern):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob(pattern))]


def _csv(name, header, rows):
    import csv
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    log(f"  wrote {name} ({len(rows)} rows)")


def stage_report():
    log("REPORT: tables from finished units")
    # leakage
    rows = []
    for r in _rows("leakage/*.json"):
        m, u = r["dev_test_metrics"], r["dev_test_metrics_unseen_inputs_only"]
        rows.append([r["model"], r["task"], r["split"], r["split_seed"], r["rows"]["dev_test"], r["overlap"]["share_input_seen"],
                     m["macro_f1"], m["accuracy"], u["macro_f1"] if u else "", r["fit_seconds"]])
    _csv("leakage_study.csv", ["model", "task", "split", "split_seed", "dev_test_rows", "share_dev_test_inputs_seen_in_train",
                               "macro_f1", "accuracy", "macro_f1_unseen_inputs_only", "fit_seconds"], rows)
    # conflict
    rows = []
    for r in _rows("conflict/*_conflict_analysis.json"):
        for pname, subs in r["results"].items():
            for sname, m in subs.items():
                if not m:
                    continue
                for c, pc in m["per_class"].items():
                    rows.append([r["model"], pname, sname, c, pc.get("support"), pc.get("precision"), pc.get("recall"), pc.get("f1"), m["macro_f1"]])
    _csv("conflict_analysis.csv", ["model", "predictor", "subset", "class", "support", "precision", "recall", "f1", "subset_macro_f1"], rows)
    # tree seeds (42 from baselines + 43-46)
    rows = []
    for t in (1, 2):
        for m in ("M1", "M2", "M3"):
            for a in ("xgb", "rf"):
                for s in TREE_SEEDS:
                    p = (BASE / f"task{t}" / m / a / "sealed_test_report.json") if s == 42 else \
                        (OUT / "tree_seeds" / f"task{t}" / m / f"{a}_seed{s}" / "sealed_test_report.json")
                    if p.exists():
                        r = json.loads(p.read_text(encoding="utf-8"))
                        tm = r["test_metrics"]
                        rows.append([t, m, a, s, r["validation_metrics"]["macro_f1"], tm["macro_f1"], tm["accuracy"],
                                     tm.get("weighted_f1", ""), r["fit_seconds"], r.get("test_predict_rows_per_s", "")])
    _csv("tree_baselines_5seeds.csv", ["task", "model", "algo", "seed", "val_macro_f1", "test_macro_f1", "test_accuracy",
                                       "test_weighted_f1", "fit_seconds", "test_predict_rows_per_s"], rows)
    summary = {}
    for t, m, a, s, v, f1, *_ in rows:
        summary.setdefault((t, m, a), []).append(f1)
    _csv("tree_baselines_5seeds_summary.csv", ["task", "model", "algo", "n_seeds", "mean_test_macro_f1", "std_test_macro_f1"],
         [[t, m, a, len(v), round(float(np.mean(v)), 6), round(float(np.std(v, ddof=1)), 6) if len(v) > 1 else ""]
          for (t, m, a), v in sorted(summary.items())])
    # kddtest
    rows = [[r["task"], r["algo"], r["seed"], r["metrics"]["full"]["macro_f1"], r["metrics"]["full"]["accuracy"],
             r["metrics"]["unseen_inputs_only"]["macro_f1"], (r["metrics"]["duplicate_inputs_only"] or {}).get("macro_f1", "")]
            for r in _rows("kddtest/task*.json")]
    _csv("kddtest_evaluation.csv", ["task", "algo", "seed", "macro_f1", "accuracy", "macro_f1_unseen_inputs", "macro_f1_duplicate_inputs"], rows)
    # matched sampler (+ IDS-MTran B1/B2 and natural trees for reference)
    rows = []
    for r in _rows("matched_sampler/*/sealed_test_report.json"):
        tm = r["test_metrics"]
        rows.append([r["algo"], "equal25 weights", r["seed"], tm["macro_f1"], tm["unsw"]["precision_malicious"], tm["unsw"]["recall_malicious"], tm["nsl"]["macro_f1"], tm["unsw"]["macro_f1"]])
    for v in ("b1", "b2"):
        p = FRAMEWORK / "runs" / "task1_binary" / "M3" / f"train_{v}_equal25_clip_cosine_lr5e4" / "sealed_test_report.json"
        if p.exists():
            tm = json.loads(p.read_text(encoding="utf-8"))["test_metrics"]
            rows.append([f"idsmtran_{v}", "equal25 sampler", 42, tm["macro_f1"], tm["unsw"]["precision_malicious"], tm["unsw"]["recall_malicious"], tm["nsl"]["macro_f1"], tm["unsw"]["macro_f1"]])
    _csv("matched_sampler_m3.csv", ["model", "sampling", "seed", "test_macro_f1", "unsw_precision", "unsw_recall", "nsl_macro_f1", "unsw_macro_f1"], rows)
    _audit()


def _audit():
    pf = json.loads((OUT / "preflight.json").read_text(encoding="utf-8")) if (OUT / "preflight.json").exists() else {}
    stages = {n: len(list(OUT.glob(g))) for n, g in [("leakage units", "leakage/*.json"), ("conflict analyses", "conflict/*_conflict_analysis.json"),
                                                     ("tree seed runs", "tree_seeds/*/*/*/sealed_test_report.json"),
                                                     ("KDDTest+ evaluations", "kddtest/task*.json"), ("matched-sampler runs", "matched_sampler/*/sealed_test_report.json")]}
    timing = [l for l in (OUT / "paper_experiments.log").read_text(encoding="utf-8").splitlines() if "STAGE" in l or "PREFLIGHT" in l or "REPORT" in l] \
        if (OUT / "paper_experiments.log").exists() else []
    md = f"""# IDS-MTran paper experiments: audit record

Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `src/paper_experiments.py`. Outputs live only in `runs/paper_experiments/`;
existing baselines, model runs and reports are read, never modified.

## Environment and data versions
- Python {pf.get('python', '?')}, {pf.get('platform', '?')}; libraries {json.dumps(pf.get('libraries', {}))}
- Gate 2D r2 partitions (SHA-256 checked against the manifest on every load):
""" + "\n".join(f"  - `{k}`: {v['rows']:,} rows, {v['cells']} cells, data `{v['data_sha256'][:12]}…`, labels `{v['labels_sha256'][:12]}…`"
               for k, v in pf.get("partitions", {}).items()) + f"""
- Sealed tests: checked by SHA-256 only in preflight; read only by Stages 3 and 5, once per new configuration.
- KDDTest+: `{pf.get('kddtest', {}).get('path', '?')}`, SHA-256 `{pf.get('kddtest', {}).get('sha256', '?')}`, {pf.get('kddtest', {}).get('rows', '?')} rows,
  encoded with the web console's Gate 2D port (tensor parity on validation: {pf.get('kddtest', {}).get('encoder_parity', '?')}).
- Preflight: {'PASS' if pf.get('all_pass') else 'not passed / not run'}

## Protocols
1. **Leakage study**: train+val rows pooled (sealed test excluded); 3 re-splits (seeds {SPLIT_SEEDS}) into 80/10/10 development
   train / val / dev-test, either by row (random) or by identical model input (duplicate-safe: every exact-duplicate input stays
   in one part). XGBoost with the fixed baseline settings, early stopping on the development val part. Overlap = share of
   dev-test rows whose exact input also appears in development train. The Gate 2D conflict-group exclusion already applies to
   the pool.
2. **Conflict analysis** (diagnostic, validation only): an input is conflicting if it carries more than one 6-class label
   across train+val. Frozen seed-42 XGBoost and IDS-MTran Task 2 are scored on all / clean / conflicting validation rows; a
   diagnostic XGBoost is retrained without conflicting groups. M2 (native 47 fields) vs M3 (12 harmonised features) is
   compared row for row on UNSW validation rows. Headline results remain the full-data ones.
3. **Tree seeds**: XGBoost and random forest, seeds {TREE_SEEDS} (42 = existing `runs/baselines`), fixed hyperparameters,
   natural prevalence, every seed evaluated once on the sealed test and all reported (mean ± sample std).
4. **KDDTest+**: frozen M1 models (IDS-MTran seeds 42-46, XGBoost and random forest seeds 42-46, logistic regression seed 42),
   both tasks, on the official file unchanged; duplicate relationships with KDDTrain+ reported, plus a separate unseen-input subset.
5. **Matched sampler**: M3 Task 1 trees trained with sample weights that give each (source × label) stratum 25% of the total
   weight, the expectation of the equal25 sampler used by IDS-MTran B1/B2. The converse (IDS-MTran with natural sampling) is a
   GPU run left as a declared follow-up.

## Units finished
""" + "\n".join(f"- {k}: {v}" for k, v in stages.items()) + """

## Stage timing (from the log)
""" + "\n".join(f"- {l}" for l in timing[-30:]) + """

## Limitations
- Tree hyperparameters are fixed defaults, not tuned; IDS-MTran's recipe was tuned on M2 validation.
- Equal25 sample weighting matches the sampler's class balance in expectation, not its batch-level sampling.
- The leakage study uses re-splits of train+val, so its absolute numbers are not the sealed-test numbers.
- KDDTest+ contains attack types absent from KDDTrain+; they are mapped to the V2 families as specified.
"""
    (OUT / "experiment_audit.md").write_text(md, encoding="utf-8")
    log("  wrote experiment_audit.md")


STAGES = {"preflight": stage_preflight, "leakage": stage_leakage, "conflict": stage_conflict, "seeds": stage_seeds,
          "kddtest": stage_kddtest, "matched": stage_matched, "report": stage_report}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in [*STAGES, "all"]:
        raise SystemExit(__doc__)
    names = ["preflight", "leakage", "conflict", "seeds", "kddtest", "matched", "report"] if sys.argv[1] == "all" else [sys.argv[1]]
    for n in names:
        t0 = time.time()
        STAGES[n]()
        log(f"{n} finished in {time.time() - t0:.0f}s")
