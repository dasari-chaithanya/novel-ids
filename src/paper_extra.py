"""
IDS-MTran paper experiments, part 3: significance, cost, KDDTest+ breakdown, cross-dataset transfer, balanced sampler.

  python paper_extra.py mcnemar       exact McNemar, IDS-MTran vs CNN / MLP / XGBoost, same rows, per seed (M1, both tasks)
  python paper_extra.py efficiency    params, FLOPs, GPU/CPU throughput, single-flow latency, train time (M1 models + trees)
  python paper_extra.py kddbreak      KDDTest+ recall on attack types seen vs unseen in KDDTrain+, per model and class
  python paper_extra.py transfer      Task 1 on the 12 shared features: train NSL-only -> test UNSW rows, and the reverse
  python paper_extra.py balanced      Task 2 XGBoost with class-balanced weights on M2 / M3, paired with natural XGBoost
  python paper_extra.py report        CSV tables + extra_audit.md from whatever has finished
  python paper_extra.py all           every stage above, in order

Rules
  * Nothing existing is modified; everything is written under runs/paper_extra/. Each unit of work is skipped when its
    output exists, so any stage can be stopped and re-run.
  * No new selection on any test set. McNemar needs row-level predictions of models whose one-time sealed-test report
    stored only metrics (full IDS-MTran, XGBoost): their frozen checkpoints are re-scored and the result must reproduce
    the stored macro-F1, otherwise the stage stops. This is a consistency re-computation, not a new evaluation.
  * New configurations (transfer, balanced) are pre-declared here, use the fixed baselines.HP settings, early-stop on
    validation rows only, and evaluate the sealed test exactly once (refuses a second time). Every seed is reported.
  * Trees, not IDS-MTran, for transfer and the balanced sampler: both questions are about the data (does the feature
    space transfer; does re-weighting move the identical-input ceiling), trees beat IDS-MTran on M2/M3 already, and the
    advisor rule is no expensive Transformer runs unless they answer a specific question.
"""
from __future__ import annotations
import csv, json, pickle, platform, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deep_experiments as de  # noqa: E402
import paper_experiments as pe  # noqa: E402
import baselines as bl  # noqa: E402
import ids_v2_train_mc as mc  # noqa: E402
from ids_v2_train import FRAMEWORK  # noqa: E402

OUT = FRAMEWORK / "runs" / "paper_extra"
SEEDS = [42, 43, 44, 45, 46]
DEEP = ["full"] + de.VARIANTS
MCNEMAR_VS = ["cnn", "mlp", "xgb"]
SRC_NAME = {0: "nsl", 1: "unsw"}


# ---------------------------------------------------------------------------------------------- helpers
def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "paper_extra.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(path)


def tree_dir(task, model, algo, seed):
    if seed == 42:
        return pe.BASE / f"task{task}" / model / algo
    return pe.OUT / "tree_seeds" / f"task{task}" / model / f"{algo}_seed{seed}"


def load_tree(task, model, algo, seed):
    d = tree_dir(task, model, algo, seed)
    return pickle.loads((d / "model.pkl").read_bytes()), json.loads((d / "sealed_test_report.json").read_text(encoding="utf-8"))


def mcnemar_exact(a_ok, b_ok):
    """Two-sided exact McNemar (binomial on discordant pairs)."""
    from scipy.stats import binom
    b = int((a_ok & ~b_ok).sum())       # A right, B wrong
    c = int((~a_ok & b_ok).sum())       # A wrong, B right
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * binom.cdf(min(b, c), n, 0.5))
    return b, c, float(p)


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj.tolist()


def raw_kdd_names(fname, n_expected=None):
    lines = [l for l in (pe.RAW_NSL / fname).read_text(encoding="utf-8").split("\n") if l.strip()]
    names = np.array([l.split(",")[41].strip().lower() for l in lines])
    if n_expected is not None and len(names) != n_expected:
        raise RuntimeError(f"{fname}: {len(names)} raw rows vs {n_expected} encoded rows; refusing to align")
    return names


# ---------------------------------------------------------------------------------------------- McNemar
def stage_mcnemar():
    log("MCNEMAR: IDS-MTran vs CNN / MLP / XGBoost, same rows, exact test per seed")
    Xt, yt, _ = de.m1_test()
    Xt4 = Xt.reshape(-1, 1, 12, 12)
    Xk, yk, _, _ = de.kddtest()
    pdir = OUT / "predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    for t in de.TASKS:
        truth = {"internal_test": (yt > 0).astype(np.int64) if t == 1 else yt,
                 "kddtest": (yk > 0).astype(np.int64) if t == 1 else yk}
        for s in SEEDS:
            out = OUT / "mcnemar" / f"task{t}_seed{s}.json"
            if out.exists():
                continue
            preds, checks = {}, {}
            # full IDS-MTran: internal predictions re-computed from best.pt and checked against the stored report
            f_int = pdir / f"task{t}_full_seed{s}_internal_test_pred.npy"
            if not f_int.exists():
                net, _, _ = de.load_net("full", t, s)
                p, _ = de.predict(net, Xt4)
                stored = json.loads((de.run_dir("full", t, s) / "sealed_test_report.json").read_text(encoding="utf-8"))["test_metrics"]["macro_f1"]
                got = de.score(t, yt, p)["macro_f1"]
                if abs(got - stored) > 5e-4:
                    raise RuntimeError(f"full task{t} seed {s}: re-scored macro-F1 {got} != stored {stored}; stopping")
                checks["full"] = {"stored": stored, "recomputed": got}
                np.save(f_int, p)
            preds[("full", "internal_test")] = np.load(f_int)
            preds[("full", "kddtest")] = np.load(de.OUT / "eval" / f"task{t}_full_seed{s}_kddtest_pred.npy")
            for v in ("cnn", "mlp"):
                for split in ("internal_test", "kddtest"):
                    preds[(v, split)] = np.load(de.OUT / "eval" / f"task{t}_{v}_seed{s}_{split}_pred.npy")
            # XGBoost: frozen model.pkl, re-scored on the M1 test and checked; KDDTest+ predicted
            x_int, x_kdd = pdir / f"task{t}_xgb_seed{s}_internal_test_pred.npy", pdir / f"task{t}_xgb_seed{s}_kddtest_pred.npy"
            if not (x_int.exists() and x_kdd.exists()):
                clf, rep = load_tree(t, "M1", "xgb", s)
                p = np.asarray(clf.predict(bl.flat(Xt))).astype(np.int64)
                stored, got = rep["test_metrics"]["macro_f1"], de.score(t, yt, p)["macro_f1"]
                if abs(got - stored) > 5e-4:
                    raise RuntimeError(f"xgb task{t} seed {s}: re-scored macro-F1 {got} != stored {stored}; stopping")
                checks["xgb"] = {"stored": stored, "recomputed": got}
                np.save(x_int, p)
                np.save(x_kdd, np.asarray(clf.predict(bl.flat(Xk))).astype(np.int64))
            preds[("xgb", "internal_test")], preds[("xgb", "kddtest")] = np.load(x_int), np.load(x_kdd)
            rec = {"task": t, "seed": s, "consistency_checks": checks, "tests": {}}
            for split, y in truth.items():
                ok_full = preds[("full", split)] == y
                for v in MCNEMAR_VS:
                    ok_v = preds[(v, split)] == y
                    b, c, p = mcnemar_exact(ok_full, ok_v)
                    rec["tests"][f"{split}|{v}"] = {"rows": int(len(y)), "acc_full": float(ok_full.mean()), "acc_other": float(ok_v.mean()),
                                                    "full_right_other_wrong": b, "full_wrong_other_right": c, "p_exact": p}
            save(out, rec)
            log(f"  task{t} seed {s}: " + "  ".join(f"{k} p={r['p_exact']:.3g} ({r['full_right_other_wrong']}/{r['full_wrong_other_right']})"
                                                     for k, r in rec["tests"].items()))


# ---------------------------------------------------------------------------------------------- efficiency
def _lstm_flops(net):
    """FlopCounterMode does not count LSTM kernels: 2 * 4 gates * h * (in + h) multiply-adds per step and layer."""
    tot = 0
    for m in net.modules():
        if isinstance(m, de.nn.LSTM):
            h, steps = m.hidden_size, 12
            for layer in range(m.num_layers):
                i = m.input_size if layer == 0 else h
                tot += steps * 2 * 4 * h * (i + h)
    return tot


def stage_efficiency():
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    out = OUT / "efficiency.json"
    if out.exists():
        log("  skip (exists) efficiency.json")
        return
    log("EFFICIENCY: params, FLOPs, throughput, latency (M1 models on KDDTest+ rows)")
    Xk, _, _, _ = de.kddtest()
    Xk = np.ascontiguousarray(Xk, dtype=np.float32)
    one = torch.from_numpy(Xk[:1])
    res = {"hardware": {"gpu": torch.cuda.get_device_name(0), "cpu_threads": torch.get_num_threads(),
                        "platform": platform.platform(), "torch": torch.__version__},
           "rows": int(len(Xk)), "notes": "GPU: BF16 autocast, batch 1024 (as in evaluation). CPU: FP32, batch 1024. "
           "Latency: one flow per call, median of 300 calls after 30 warm-up calls. Laptop GPU; absolute numbers are indicative, ratios matter.",
           "models": {}}
    dev = torch.device("cuda")
    for v in DEEP:
        net, _, _ = de.load_net(v, 1, 42)
        net.eval()
        r = {"params": de.n_params(net)}
        # train mode bypasses the fused TransformerEncoder fast path, which FlopCounterMode cannot see
        net.train()
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            net(one.repeat(2, 1, 1, 1), mask=None)
        net.eval()
        r["flops_per_flow"] = int(fc.get_total_flops()) // 2 + _lstm_flops(net)
        # GPU throughput (median of 3 passes)
        de.predict(net, Xk[:4096])
        r["gpu_rows_per_s"] = round(float(np.median([de.predict(net, Xk)[1] for _ in range(3)])))
        # CPU throughput
        net.to("cpu")
        with torch.no_grad():
            net(torch.from_numpy(Xk[:1024]), mask=None)
            t0 = time.perf_counter()
            for i in range(0, len(Xk), 1024):
                net(torch.from_numpy(Xk[i:i + 1024]), mask=None)
            r["cpu_rows_per_s"] = round(len(Xk) / (time.perf_counter() - t0))
            lat = []
            for k in range(330):
                t0 = time.perf_counter(); net(one, mask=None); lat.append(time.perf_counter() - t0)
            r["cpu_latency_ms"] = round(1000 * float(np.median(lat[30:])), 3)
        net.to(dev)
        g1 = one.to(dev)
        with torch.no_grad():
            lat = []
            for k in range(330):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    net(g1, mask=None)
                torch.cuda.synchronize(); lat.append(time.perf_counter() - t0)
        r["gpu_latency_ms"] = round(1000 * float(np.median(lat[30:])), 3)
        # training cost from the evaluation records (all seeds, both tasks)
        for t in de.TASKS:
            ev = [json.loads((de.OUT / "eval" / f"task{t}_{v}_seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
            per_ep = [e["train_seconds"] / e["epochs_trained"] for e in ev if e.get("train_seconds") and e.get("epochs_trained")]
            r[f"task{t}_train_s_per_epoch_median"] = round(float(np.median(per_ep)), 1) if per_ep else None
        res["models"][v] = r
        log(f"  {v:13s} {r['params']:>8,} params  {r['flops_per_flow']/1e6:7.2f} MFLOPs  GPU {r['gpu_rows_per_s']:>9,}/s  "
            f"CPU {r['cpu_rows_per_s']:>8,}/s  lat CPU {r['cpu_latency_ms']} ms GPU {r['gpu_latency_ms']} ms")
        del net
        torch.cuda.empty_cache()
    Xf = bl.flat(Xk)
    for algo in ("xgb", "rf", "lr"):
        clf, _ = load_tree(1, "M1", algo, 42)
        fit = json.loads((pe.BASE / "task1" / "M1" / algo / "fit_report.json").read_text(encoding="utf-8"))
        r = {"fit_seconds_task1": fit["fit_seconds"]}
        if algo == "xgb":
            clf.set_params(device="cpu")
            r["trees"] = int(clf.get_booster().num_boosted_rounds())
        if algo == "rf":
            r["trees"], r["total_nodes"] = len(clf.estimators_), int(sum(e.tree_.node_count for e in clf.estimators_))
        clf.predict(Xf[:1024])
        t0 = time.perf_counter(); clf.predict(Xf); r["cpu_rows_per_s"] = round(len(Xf) / (time.perf_counter() - t0))
        lat = []
        for k in range(130):
            t0 = time.perf_counter(); clf.predict(Xf[:1]); lat.append(time.perf_counter() - t0)
        r["cpu_latency_ms"] = round(1000 * float(np.median(lat[30:])), 3)
        res["models"][algo] = r
        log(f"  {algo:13s} CPU {r['cpu_rows_per_s']:>8,}/s  lat CPU {r['cpu_latency_ms']} ms  fit {r['fit_seconds_task1']} s")
    save(out, res)


# ---------------------------------------------------------------------------------------------- KDDTest+ breakdown
def stage_kddbreak():
    out = OUT / "kddtest_breakdown.json"
    if out.exists():
        log("  skip (exists) kddtest_breakdown.json")
        return
    log("KDDBREAK: KDDTest+ recall on attack types seen vs unseen in KDDTrain+")
    Xk, yk, _, _ = de.kddtest()
    names = raw_kdd_names("KDDTest+.txt", len(yk))
    train_names = set(raw_kdd_names("KDDTrain+.txt"))
    is_att = yk > 0
    unseen = is_att & ~np.isin(names, list(train_names))
    seen = is_att & ~unseen
    res = {"rows": int(len(yk)), "normal_rows": int((~is_att).sum()), "seen_type_attack_rows": int(seen.sum()),
           "unseen_type_attack_rows": int(unseen.sum()),
           "unseen_types": {n: int((names == n).sum()) for n in sorted(set(names[unseen]))},
           "unseen_rows_per_class": {de.CLASSES[k]: int((unseen & (yk == k)).sum()) for k in range(1, 4)},
           "seen_rows_per_class": {de.CLASSES[k]: int((seen & (yk == k)).sum()) for k in range(1, 4)}, "models": {}}
    Xf = bl.flat(Xk)

    def preds(model, t, s):
        if model in DEEP:
            return np.load(de.OUT / "eval" / f"task{t}_{model}_seed{s}_kddtest_pred.npy")
        clf, _ = load_tree(t, "M1", model, s)
        return np.asarray(clf.predict(Xf)).astype(np.int64)

    for model in DEEP + ["xgb", "rf"]:
        for t in de.TASKS:
            per_seed = []
            for s in SEEDS:
                p = preds(model, t, s)
                det = p > 0                                   # flagged as an attack (any family in Task 2)
                r = {"normal_false_alarm_rate": float(det[~is_att].mean()),
                     "detect_seen": float(det[seen].mean()), "detect_unseen": float(det[unseen].mean()),
                     "detect_unseen_by_type": {n: float(det[unseen & (names == n)].mean()) for n in res["unseen_types"]}}
                if t == 2:
                    for k in range(1, 4):
                        for nm, m in (("seen", seen), ("unseen", unseen)):
                            sel = m & (yk == k)
                            r[f"family_recall_{nm}_{de.CLASSES[k]}"] = float((p[sel] == k).mean()) if sel.any() else None
                per_seed.append(r)
            res["models"][f"task{t}|{model}"] = per_seed
            log(f"  task{t} {model:13s} detect seen {np.mean([r['detect_seen'] for r in per_seed]):.3f}  "
                f"unseen {np.mean([r['detect_unseen'] for r in per_seed]):.3f}  "
                f"false alarm {np.mean([r['normal_false_alarm_rate'] for r in per_seed]):.3f}")
    save(out, res)


# ---------------------------------------------------------------------------------------------- transfer
def stage_transfer():
    log("TRANSFER: Task 1 on the 12 shared features (M3 B1 input), single-source training")
    Xtr, ytr6, str_, _, ids_tr = pe.partition("M3", "train")
    Xva, yva6, sva, _, _ = pe.partition("M3", "val")
    Xte, yte6, ste, tsha = bl.load_test("M3")
    for src_code in (0, 1):
        tgt_code = 1 - src_code
        tr, va = str_ == src_code, sva == src_code
        for algo in ("xgb", "rf"):
            for seed in SEEDS:
                d = OUT / "transfer" / f"{SRC_NAME[src_code]}_to_{SRC_NAME[tgt_code]}" / f"{algo}_seed{seed}"
                if (d / "sealed_test_report.json").exists():
                    continue
                ytr, yva = (ytr6[tr] > 0).astype(np.int64), (yva6[va] > 0).astype(np.int64)
                clf = pe.build_tree(algo, 1, 2, int(tr.sum()), seed)
                fit_s = pe.fit_tree(clf, algo, Xtr[tr], ytr, Xva[va], yva)
                pva, _ = pe.predict(clf, Xva[va])
                pte, _ = pe.predict(clf, Xte)
                d.mkdir(parents=True, exist_ok=True)
                rep = {"task": 1, "input": "M3 B1 (12 harmonised features)", "algo": algo, "seed": seed,
                       "train_source": SRC_NAME[src_code], "target": SRC_NAME[tgt_code], "hyperparameters": bl.HP[algo],
                       "train_rows": int(tr.sum()), "train_identity": ids_tr, "test_sha256": tsha,
                       "selection": "XGBoost early stopping on source-domain validation rows only",
                       "phase": "sealed_test_one_time", "fit_seconds": round(fit_s, 1), "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "validation_metrics_source": pe.score(1, yva6[va], pva, 2),
                       "test_in_domain": pe.score(1, yte6[ste == src_code], pte[ste == src_code], 2),
                       "test_cross_domain": pe.score(1, yte6[ste == tgt_code], pte[ste == tgt_code], 2)}
                with (d / "sealed_test_report.json").open("x", encoding="utf-8") as f:
                    json.dump(rep, f, indent=1)
                log(f"  {SRC_NAME[src_code]}->{SRC_NAME[tgt_code]} {algo} seed {seed}: in-domain "
                    f"{rep['test_in_domain']['macro_f1']}  cross {rep['test_cross_domain']['macro_f1']}  fit {fit_s:.0f}s")
    pe._CACHE.clear()


# ---------------------------------------------------------------------------------------------- balanced sampler
def stage_balanced():
    log("BALANCED: Task 2 XGBoost, class-balanced sample weights n / (K * n_k), M3 then M2")
    for model in ("M3", "M2"):
        pending = [s for s in SEEDS if not (OUT / "balanced" / model / f"xgb_seed{s}" / "sealed_test_report.json").exists()]
        if not pending:
            continue
        Xtr, ytr6, _, _, ids_tr = pe.partition(model, "train")
        Xva, yva6, sva, _, _ = pe.partition(model, "val")
        Xte, yte6, ste, tsha = bl.load_test(model)
        nc = pe.n_classes_of(2, model)
        counts = np.bincount(ytr6, minlength=nc).astype(np.float64)
        w = (len(ytr6) / (nc * np.maximum(counts, 1)))[ytr6]
        for seed in pending:
            d = OUT / "balanced" / model / f"xgb_seed{seed}"
            clf = pe.build_tree("xgb", 2, nc, len(ytr6), seed)
            fit_s = pe.fit_tree(clf, "xgb", Xtr, ytr6, Xva, yva6, w=w)
            pva, _ = pe.predict(clf, Xva)
            pte, _ = pe.predict(clf, Xte)
            d.mkdir(parents=True, exist_ok=True)
            rep = {"task": 2, "model": model, "algo": "xgb", "seed": seed, "hyperparameters": bl.HP["xgb"],
                   "sampling": "class-balanced sample weights n / (K * n_k), validation unweighted",
                   "class_counts_train": counts.astype(int).tolist(), "train_identity": ids_tr, "test_sha256": tsha,
                   "phase": "sealed_test_one_time", "fit_seconds": round(fit_s, 1), "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "validation_metrics": pe.score(2, yva6, pva, nc, sva), "test_metrics": pe.score(2, yte6, pte, nc, ste)}
            with (d / "sealed_test_report.json").open("x", encoding="utf-8") as f:
                json.dump(rep, f, indent=1)
            nat = load_tree(2, model, "xgb", seed)[1]["test_metrics"]["macro_f1"]
            log(f"  {model} seed {seed}: balanced test macro-F1 {rep['test_metrics']['macro_f1']}  (natural {nat})  fit {fit_s:.0f}s")
        del Xtr, Xva, Xte
        pe._CACHE.clear()


# ---------------------------------------------------------------------------------------------- report
def _csv(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _ci(x):
    from scipy.stats import t as tdist
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def stage_report():
    log("REPORT")
    md = ["# Paper experiments part 3: audit", "", f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}. Rules: see the module docstring of src/paper_extra.py.", ""]
    # McNemar
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((OUT / "mcnemar").glob("*.json"))]
    if recs:
        rows, md_rows = [], []
        for t in de.TASKS:
            for key in sorted({k for r in recs for k in r["tests"]}):
                rr = [r for r in recs if r["task"] == t and key in r["tests"]]
                if not rr:
                    continue
                ps = [r["tests"][key]["p_exact"] for r in rr]
                adj = holm(ps)
                for r, pa in zip(rr, adj):
                    x = r["tests"][key]
                    rows.append([t, key.split("|")[0], key.split("|")[1], r["seed"], x["rows"], round(x["acc_full"], 6), round(x["acc_other"], 6),
                                 x["full_right_other_wrong"], x["full_wrong_other_right"], f"{x['p_exact']:.4g}", f"{pa:.4g}"])
                sig = sum(p < 0.05 for p in adj)
                better = sum(r["tests"][key]["full_right_other_wrong"] > r["tests"][key]["full_wrong_other_right"] for r in rr)
                md_rows.append(f"| {t} | {key.split('|')[0]} | IDS-MTran vs {key.split('|')[1]} | {better}/{len(rr)} | {sig}/{len(rr)} |")
        _csv("mcnemar.csv", ["task", "split", "other", "seed", "rows", "acc_idsmtran", "acc_other", "idsmtran_right_other_wrong",
                             "idsmtran_wrong_other_right", "p_exact", "p_holm_over_seeds"], rows)
        md += ["## McNemar (exact, paired rows, per seed; Holm over the 5 seeds)", "",
               "| Task | Split | Comparison | Seeds where IDS-MTran has more wins | Seeds significant (Holm p<0.05) |", "|---|---|---|---|---|"] + md_rows + [""]
        chk = [(r["task"], r["seed"], k, v) for r in recs for k, v in r["consistency_checks"].items()]
        md += ["Re-scoring consistency (stored one-time macro-F1 vs re-computed from frozen checkpoint): "
               + ", ".join(f"task{t} s{s} {k} {v['stored']}={v['recomputed']:.6f}" for t, s, k, v in chk), ""]
    # efficiency
    if (OUT / "efficiency.json").exists():
        e = json.loads((OUT / "efficiency.json").read_text(encoding="utf-8"))
        keys = ["params", "flops_per_flow", "gpu_rows_per_s", "cpu_rows_per_s", "gpu_latency_ms", "cpu_latency_ms",
                "task1_train_s_per_epoch_median", "task2_train_s_per_epoch_median", "fit_seconds_task1", "trees", "total_nodes"]
        _csv("efficiency.csv", ["model"] + keys, [[m] + [r.get(k) for k in keys] for m, r in e["models"].items()])
        md += ["## Efficiency", "", f"Hardware: {e['hardware']}. {e['notes']}", "", "See efficiency.csv.", ""]
    # KDDTest+ breakdown
    if (OUT / "kddtest_breakdown.json").exists():
        k = json.loads((OUT / "kddtest_breakdown.json").read_text(encoding="utf-8"))
        rows = []
        for key, per in k["models"].items():
            t, m = key.split("|")
            row = [t[-1], m]
            for f in ("detect_seen", "detect_unseen", "normal_false_alarm_rate"):
                mu, h = _ci([r[f] for r in per]); row += [round(mu, 4), round(h, 4)]
            if t == "task2":
                for c in de.CLASSES[1:]:
                    for nm in ("seen", "unseen"):
                        vals = [r[f"family_recall_{nm}_{c}"] for r in per if r[f"family_recall_{nm}_{c}"] is not None]
                        row.append(round(float(np.mean(vals)), 4) if vals else "")
            rows.append(row)
        hdr = ["task", "model", "detect_seen", "ci", "detect_unseen", "ci", "false_alarm", "ci"] + \
              [f"recall_{nm}_{c}" for c in de.CLASSES[1:] for nm in ("seen", "unseen")]
        _csv("kddtest_breakdown.csv", hdr, rows)
        md += ["## KDDTest+ breakdown", "", f"{k['unseen_type_attack_rows']:,} of {k['seen_type_attack_rows'] + k['unseen_type_attack_rows']:,} attack rows "
               f"are attack types absent from KDDTrain+ ({len(k['unseen_types'])} types: {k['unseen_types']}). Unseen rows per class: {k['unseen_rows_per_class']}.",
               "Detection = predicted as any attack. See kddtest_breakdown.csv.", ""]
    # transfer
    tr = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((OUT / "transfer").glob("*/*/sealed_test_report.json"))]
    if tr:
        rows = []
        for direction in sorted({f"{r['train_source']}->{r['target']}" for r in tr}):
            for algo in ("xgb", "rf"):
                rr = [r for r in tr if f"{r['train_source']}->{r['target']}" == direction and r["algo"] == algo]
                if not rr:
                    continue
                ind, crs = _ci([r["test_in_domain"]["macro_f1"] for r in rr]), _ci([r["test_cross_domain"]["macro_f1"] for r in rr])
                rows.append([direction, algo, len(rr), round(ind[0], 4), round(ind[1], 4), round(crs[0], 4), round(crs[1], 4),
                             round(float(np.mean([r["test_cross_domain"]["recall_malicious"] for r in rr])), 4) if "recall_malicious" in rr[0]["test_cross_domain"] else "",
                             round(float(np.mean([r["test_cross_domain"]["precision_malicious"] for r in rr])), 4) if "precision_malicious" in rr[0]["test_cross_domain"] else ""])
        _csv("transfer.csv", ["direction", "algo", "seeds", "in_domain_macro_f1", "ci", "cross_domain_macro_f1", "ci",
                              "cross_recall_malicious", "cross_precision_malicious"], rows)
        md += ["## Cross-dataset transfer (Task 1, 12 shared features)", "", "| Direction | Algo | In-domain macro-F1 | Cross-domain macro-F1 |", "|---|---|---|---|"]
        md += [f"| {r[0]} | {r[1]} | {r[3]} ± {r[4]} | {r[5]} ± {r[6]} |" for r in rows] + [""]
    # balanced
    ba = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((OUT / "balanced").glob("*/*/sealed_test_report.json"))]
    if ba:
        rows, md_rows = [], []
        for model in ("M2", "M3"):
            rr = sorted([r for r in ba if r["model"] == model], key=lambda r: r["seed"])
            if not rr:
                continue
            nat = {r["seed"]: load_tree(2, model, "xgb", r["seed"])[1]["test_metrics"] for r in rr}
            diff = [r["test_metrics"]["macro_f1"] - nat[r["seed"]]["macro_f1"] for r in rr]
            mu, h = _ci(diff)
            for r in rr:
                pc_b, pc_n = r["test_metrics"]["per_class"], nat[r["seed"]]["per_class"]
                rows.append([model, r["seed"], r["test_metrics"]["macro_f1"], nat[r["seed"]]["macro_f1"]] +
                            [f"{pc_b.get(c, {}).get('f1', '')}/{pc_n.get(c, {}).get('f1', '')}" for c in pe.CLASSES])
            md_rows.append(f"| {model} | {np.mean([r['test_metrics']['macro_f1'] for r in rr]):.4f} | "
                           f"{np.mean([nat[r['seed']]['macro_f1'] for r in rr]):.4f} | {mu:+.4f} ± {h:.4f} |")
        _csv("balanced.csv", ["model", "seed", "balanced_macro_f1", "natural_macro_f1"] + [f"f1_{c}_balanced/natural" for c in pe.CLASSES], rows)
        md += ["## Class-balanced XGBoost, Task 2 (paired with natural-prevalence XGBoost, same seed)", "",
               "| Model | Balanced | Natural | Paired diff (95% CI) |", "|---|---|---|---|"] + md_rows + ["", "Per-class F1 in balanced.csv.", ""]
    (OUT / "extra_audit.md").write_text("\n".join(md), encoding="utf-8")
    log("  wrote CSVs + extra_audit.md")


STAGES = {"mcnemar": stage_mcnemar, "efficiency": stage_efficiency, "kddbreak": stage_kddbreak,
          "transfer": stage_transfer, "balanced": stage_balanced, "report": stage_report}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in list(STAGES) + ["all"]:
        print(__doc__)
        sys.exit(1)
    names = list(STAGES) if sys.argv[1] == "all" else [sys.argv[1]]
    for n in names:
        t0 = time.time()
        STAGES[n]()
        log(f"{n} finished in {time.time() - t0:.0f}s")
