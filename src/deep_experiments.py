"""
IDS-MTran paper experiments, part 2: deep baselines and IDS-MTran ablations on M1 (NSL-KDD), both tasks, 5 seeds,
scored on the internal sealed test and on the official KDDTest+.

  python deep_experiments.py preflight      checks + KDDTest+ reproduction + one forward pass per variant (no training)
  python deep_experiments.py train          trains every pending (variant, task, seed); resumable
  python deep_experiments.py evaluate       internal sealed test (once per run) + KDDTest+, predictions saved
  python deep_experiments.py report         tables, paired differences vs full IDS-MTran, costs, audit
  python deep_experiments.py all            preflight, train, evaluate, report

Design
  * Training uses the frozen v2 runners unchanged (ids_v2_train.py / ids_v2_train_mc.py): only the network they build
    is swapped, exactly as run_seed.py swaps the seed. Same data, recipe (BF16 autocast, fused Adam (0.99, 0.9999),
    LR 5e-4 warmup + cosine, clip 1.0, batch 64, focal gamma 2, 10 epochs, early stop 3 / +0.001), per-epoch shuffle
    default_rng(seed + epoch) and validation-only selection. No per-model tuning: every variant gets this one recipe.
  * "full" is the existing IDS-MTran M1 run for each seed (same runner, same recipe); it is not retrained.
  * Seeds 42-46 for every variant; every seed is reported; nothing is selected by test or KDDTest+ results.
  * New runs live in runs/<task>/M1/train_paper_<variant>_seed<s>; tables and predictions in runs/paper_deep/.
"""
from __future__ import annotations
import json, math, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import ids_v2_train as t1  # noqa: E402
from ids_v2_train import DATA, FRAMEWORK, sha256, arch, metrics as metrics_bin  # noqa: E402

OUT = FRAMEWORK / "runs" / "paper_deep"
PY = sys.executable
SEEDS = [42, 43, 44, 45, 46]
TASKS = [1, 2]
BASELINES = ["mlp", "cnn", "lstm_rows", "transformer"]
FAILED = {"lstm": "144-cell LSTM: collapsed to the majority class on every seed (val macro-F1 0.3477 binary, 0.1738 "
                  "family); replaced by lstm_rows before any test or KDDTest+ evaluation. Runs kept in train_paper_lstm_seed*."}
ABLATIONS = ["no_cfe", "no_pwp", "single_branch"]
VARIANTS = BASELINES + ABLATIONS
M1_TEST = ("m1_test.npz", "9e7f9f59eb73175e12d14a3ebca23f7729e14527d42ff09f74c232e7d403b46b")
CLASSES = ["Normal", "DoS/DDoS", "Recon", "Exploits"]


# ---------------------------------------------------------------------------------------------- networks
class MLP(nn.Module):
    """Flattened 144 cells -> 256 -> 128 -> classes."""
    def __init__(self, n_classes=2):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(144, 256), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, n_classes))

    def forward(self, x, mask=None):
        return self.net(x)


class CNN(nn.Module):
    """Plain single-scale CNN on the 12x12 grid."""
    def __init__(self, n_classes=2):
        super().__init__()
        blk = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
        self.net = nn.Sequential(*blk(1, 32), *blk(32, 64), nn.MaxPool2d(2), *blk(64, 64),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, n_classes))

    def forward(self, x, mask=None):
        return self.net(x)


class LSTMNet(nn.Module):
    """FAILED first configuration, kept for the record: the 144 cells as a sequence of scalars -> embed 32 ->
    2-layer LSTM(64) -> last state. Collapsed to predicting Normal on every seed (validation), so it is not used."""
    def __init__(self, n_classes=2):
        super().__init__()
        self.emb = nn.Linear(1, 32)
        self.lstm = nn.LSTM(32, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Linear(64, n_classes)

    def forward(self, x, mask=None):
        h, _ = self.lstm(self.emb(x.reshape(len(x), 144, 1)))
        return self.head(h[:, -1])


class LSTMRows(nn.Module):
    """The 12x12 grid as 12 time steps of 12 values -> 2-layer LSTM(64) -> mean over steps -> classes."""
    def __init__(self, n_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(12, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Linear(64, n_classes)

    def forward(self, x, mask=None):
        h, _ = self.lstm(x.reshape(len(x), 12, 12))
        return self.head(h.mean(1))


class PlainTransformer(nn.Module):
    """One IDS-MTran Transformer branch without the CNN: cell embedding + fixed sinusoidal positions,
    2-layer encoder (d 64, 4 heads, ff 256, dropout 0.2), mean pool, linear head."""
    def __init__(self, n_classes=2):
        super().__init__()
        self.emb = nn.Linear(1, 64)
        self.register_buffer("pos", arch.sinusoidal_positional_embedding(144, 64), persistent=False)
        layer = nn.TransformerEncoderLayer(64, 4, 256, 0.2, batch_first=True, activation="relu")
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(64, n_classes)

    def forward(self, x, mask=None):
        t = self.emb(x.reshape(len(x), 144, 1)) + self.pos
        return self.head(self.enc(t).mean(1))


class _MeanFuse(nn.Module):
    def forward(self, t1, t2, t3):
        return (t1 + t2 + t3) / 3.0


class _SingleP2CNN(nn.Module):
    """P2 path only (3x3 dilated conv + PwP); returns it three times for the shared plumbing."""
    def __init__(self, base):
        super().__init__()
        self.p2, self.pwp_p2 = base.p2, base.pwp_p2

    def forward(self, x):
        f = self.pwp_p2(self.p2(x))
        return f, f, f


class IDSMTranAblation(arch.IDSMTranBinary):
    """IDSMTranBinary with one component removed (documented capacity changes in ABLATION_NOTES)."""
    def __init__(self, kind, n_classes=2):
        super().__init__(side=12, in_channels=1, n_classes=n_classes)
        self.kind = kind
        if kind == "no_cfe":
            self.cfe = _MeanFuse()
        elif kind == "no_pwp":
            self.cnn.pwp_p1 = self.cnn.pwp_p2 = self.cnn.pwp_p3 = nn.Identity()
        elif kind == "single_branch":
            self.cnn = _SingleP2CNN(self.cnn)
            self.branches = nn.ModuleList([self.branches[0]])
        else:
            raise ValueError(kind)

    def forward(self, x, mask=None):
        if self.kind != "single_branch":
            return super().forward(x, mask)
        f, _, _ = self.cnn(x)
        t = self.proj(f.flatten(2).transpose(1, 2)) + self.pos_enc
        return self.head(self.branches[0](t).mean(dim=1))


ABLATION_NOTES = {
    "no_cfe": "CFE (concat + linear + LayerNorm + residual) replaced by the plain mean of the three branch outputs; removes the fusion layer's parameters.",
    "no_pwp": "PwP (avg-pool + upsample residual, 0 parameters) removed from all three branches; parameter count unchanged.",
    "single_branch": "Only the P2 path (3x3 dilated conv + PwP) and one Transformer branch; no top-down fusion, no CFE; about one third of the encoder parameters.",
}


def build(variant, n_classes):
    nets = {"mlp": MLP, "cnn": CNN, "lstm": LSTMNet, "lstm_rows": LSTMRows, "transformer": PlainTransformer}
    return nets[variant](n_classes) if variant in nets else IDSMTranAblation(variant, n_classes)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------------------------- paths
def run_dir(variant, task, seed):
    sub = "task1_binary" if task == 1 else "task2_multiclass"
    if variant == "full":
        name = "clip_cosine_lr5e4" + ("" if seed == 42 else f"_seed{seed}")
    else:
        name = f"paper_{variant}_seed{seed}"
    return FRAMEWORK / "runs" / sub / "M1" / f"train_{name}"


def finished(d: Path):
    reps = sorted(d.glob("report_*.json"), key=lambda p: p.stat().st_mtime)
    if not reps:
        return False
    return str(json.loads(reps[-1].read_text(encoding="utf-8")).get("stop_reason", "")).startswith(("epochs_completed", "early_stop"))


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "deep_experiments.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------------------------- data
def kddtest():
    """KDDTest+ encoded with the web console's verified Gate 2D port (same as paper_experiments Stage 4)."""
    import paper_experiments as pe
    pre = pe._gate2d()
    kt = pe.RAW_NSL / "KDDTest+.txt"
    src, tokens, labels, _, _ = pre.read(kt.read_text(encoding="utf-8"))
    inputs, _, ok, notes = pre.transform(src, tokens)
    if src != "nsl" or not ok.all() or any(v is None for v in labels):
        raise RuntimeError("KDDTest+ did not encode cleanly")
    dup = json.loads((pe.OUT / "kddtest" / "duplicates.json").read_text(encoding="utf-8")) if (pe.OUT / "kddtest" / "duplicates.json").exists() else None
    return inputs["M1"].reshape(-1, 1, 12, 12), np.array(labels, dtype=np.int64), sha256(kt), dup


def m1_test():
    path = DATA / M1_TEST[0]
    got = sha256(path)
    if got != M1_TEST[1]:
        raise RuntimeError("m1_test.npz SHA-256 mismatch; refusing")
    import paper_experiments as pe
    from audit_task2_labels import load_raw_labels
    with np.load(path, allow_pickle=False) as z:
        X = np.ascontiguousarray(z["X"], dtype=np.float32); yb = np.asarray(z["y"], dtype=np.int64); rid = z["row_id"]
    lab = load_raw_labels()
    y6 = np.array([lab[r.decode()] for r in rid], dtype=np.int64)
    if not np.all((y6 == 0) == (yb == 0)):
        raise RuntimeError("recovered test labels disagree with binary y")
    return X, y6, got


def predict(net, X, batch=1024):
    dev = torch.device("cuda")
    net.to(dev).eval()
    out = []
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out.append(net(xb, mask=None).float().argmax(1).cpu().numpy())
    torch.cuda.synchronize()
    return np.concatenate(out), len(X) / (time.perf_counter() - t0)


def load_net(variant, task, seed):
    d = run_dir(variant, task, seed)
    best = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
    nc = 2 if task == 1 else 4
    net = arch.IDSMTranBinary(side=12, in_channels=1, n_classes=nc) if variant == "full" else build(variant, nc)
    net.load_state_dict(best["model"], strict=True)
    return net, int(best["epoch"]), best.get("val", {})


def score(task, y6, pred):
    import ids_v2_train_mc as mc
    return metrics_bin((y6 > 0).astype(np.int64), pred) if task == 1 else mc.metrics_mc(y6, pred, 4)


# ---------------------------------------------------------------------------------------------- stages
def stage_preflight():
    log("PREFLIGHT (no training)")
    rep = {"checks": []}
    Xk, yk, ksha, dup = kddtest()
    counts = {CLASSES[k]: int((yk == k).sum()) for k in range(4)}
    rep["kddtest"] = {"rows": len(yk), "sha256": ksha, "class_counts": counts, "duplicates": dup,
                      "label_handling": "all 38 KDDTest+ attack names map to the four V2 families present in training "
                                        "(unseen attack types such as mscan, apache2, snmpguess join their family); no row excluded; "
                                        "macro-F1 over the 4 classes, all present"}
    log(f"  KDDTest+ {len(yk):,} rows, classes {counts}")
    # Check 1: the KDDTest+ evaluation reproduces Stage 4 exactly
    import paper_experiments as pe
    for task in TASKS:
        net, _, _ = load_net("full", task, 42)
        p, _ = predict(net, Xk)
        got = score(task, yk, p)["macro_f1"]
        ref = json.loads((pe.OUT / "kddtest" / f"task{task}_idsmtran_seed42.json").read_text(encoding="utf-8"))["metrics"]["full"]["macro_f1"]
        rep["checks"].append({"check": f"KDDTest+ task{task} full IDS-MTran seed 42 reproduces Stage 4", "got": got, "stage4": ref, "pass": got == ref})
        log(f"  reproduce Stage 4 task{task}: {got} vs {ref} -> {got == ref}")
    # every existing full run present, every variant builds and runs forward
    for task in TASKS:
        for s in SEEDS:
            ok = (run_dir("full", task, s) / "best.pt").exists()
            rep["checks"].append({"check": f"full IDS-MTran task{task} seed {s} present", "pass": ok})
    rep["variants"] = {}
    x = torch.zeros(4, 1, 12, 12)
    for v in ["full"] + VARIANTS:
        for nc in (2, 4):
            net = arch.IDSMTranBinary(side=12, in_channels=1, n_classes=nc) if v == "full" else build(v, nc)
            y = net(x, mask=None)
            assert y.shape == (4, nc), (v, y.shape)
        rep["variants"][v] = {"params_binary": n_params(arch.IDSMTranBinary(side=12, in_channels=1) if v == "full" else build(v, 2)),
                              "note": ABLATION_NOTES.get(v, "")}
        log(f"  {v:13s} forward OK, {rep['variants'][v]['params_binary']:,} parameters")
    rep["all_pass"] = all(c["pass"] for c in rep["checks"])
    save(OUT / "preflight.json", rep)
    log(f"PREFLIGHT {'PASS' if rep['all_pass'] else 'FAIL'}")
    if not rep["all_pass"]:
        raise SystemExit("preflight failed")


def stage_train():
    todo = [(v, t, s) for t in TASKS for v in VARIANTS for s in SEEDS if not finished(run_dir(v, t, s))]
    log(f"TRAIN: {len(todo)} runs pending")
    for v, t, s in todo:
        d = run_dir(v, t, s)
        args = [PY, "-u", str(Path(__file__)), "_train_one", v, str(t), str(s)]
        if (d / "recovery_latest.pt").exists():
            args.append("--resume")
        log(f"  train {v} task{t} seed {s}{' (resume)' if '--resume' in args else ''}")
        t0 = time.time()
        r = subprocess.run(args, capture_output=True, text=True)
        tail = [l for l in r.stdout.splitlines() if l.startswith(("STOP", "BEST", "Traceback")) or "Error" in l][-2:]
        if r.returncode != 0 or not finished(d):
            log(f"  FAILED {v} task{t} seed {s} (exit {r.returncode}): {r.stderr.strip().splitlines()[-1:] if r.stderr else tail}")
            raise SystemExit("training failed; re-run 'train' to resume")
        log(f"  done {v} task{t} seed {s} in {time.time() - t0:.0f}s  {tail[-1] if tail else ''}")


def _train_one(variant, task, seed, resume):
    """Child process: patch the frozen runner's seed and network builder, then run it unchanged."""
    t1.SEED = seed
    name = f"paper_{variant}_seed{seed}"
    argv = ["--model", "M1", "--run-name", name] + (["--resume"] if resume else [])
    torch.cuda.reset_peak_memory_stats()
    if task == 1:
        arch.build_m1 = lambda: build(variant, 2)
        sys.argv = ["ids_v2_train.py"] + argv
        t1.main()
    else:
        import ids_v2_train_mc as mc
        mc.SEED = seed
        mc.build_model = lambda mid, mask_mode, n: build(variant, n)
        sys.argv = ["ids_v2_train_mc.py"] + argv
        mc.main()
    d = run_dir(variant, task, seed)
    save(d / "paper_variant.json", {"variant": variant, "task": task, "seed": seed, "note": ABLATION_NOTES.get(variant, ""),
                                    "params": n_params(build(variant, 2 if task == 1 else 4)),
                                    "peak_gpu_memory_mb_this_invocation": round(torch.cuda.max_memory_allocated() / 2**20, 1)})


def stage_evaluate():
    log("EVALUATE: internal sealed test (once per run) + KDDTest+")
    Xk, yk, ksha, _ = kddtest()
    Xt, yt, tsha = m1_test()
    Xt = Xt.reshape(-1, 1, 12, 12)
    (OUT / "eval").mkdir(parents=True, exist_ok=True)
    for t in TASKS:
        for v in ["full"] + VARIANTS:
            for s in SEEDS:
                d = run_dir(v, t, s)
                out = OUT / "eval" / f"task{t}_{v}_seed{s}.json"
                if out.exists():
                    continue
                if not (d / "best.pt").exists() or (v != "full" and not finished(d)):
                    log(f"  not trained yet: {v} task{t} seed {s}")
                    continue
                net, epoch, val = load_net(v, t, s)
                pk, rps = predict(net, Xk)
                rec = {"variant": v, "task": t, "seed": s, "run_dir": str(d), "selected_epoch": epoch,
                       "validation_macro_f1": val.get("macro_f1"), "params": n_params(net),
                       "kddtest_sha256": ksha, "kddtest": score(t, yk, pk), "kddtest_rows_per_s": round(rps)}
                # internal sealed test: reuse the one-time report for full; evaluate new runs once
                sealed = d / "sealed_test_report.json"
                if v == "full" or sealed.exists():
                    # never re-run the sealed test: reuse the one-time report (also covers a crash after it was written)
                    rec["internal_test"] = json.loads(sealed.read_text(encoding="utf-8"))["test_metrics"]
                else:
                    pt, _ = predict(net, Xt)
                    rec["internal_test"] = score(t, yt, pt)
                    with sealed.open("x", encoding="utf-8") as f:
                        json.dump({"phase": "sealed_test_one_time", "variant": v, "task": t, "seed": s, "test_sha256": tsha,
                                   "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"), "checkpoint_epoch": epoch,
                                   "test_metrics": rec["internal_test"]}, f, indent=1)
                    np.save(OUT / "eval" / f"task{t}_{v}_seed{s}_internal_test_pred.npy", pt)
                np.save(OUT / "eval" / f"task{t}_{v}_seed{s}_kddtest_pred.npy", pk)
                ep = d / "train_log.jsonl"
                if ep.exists():
                    rows = [json.loads(l) for l in ep.read_text(encoding="utf-8").splitlines() if '"type": "epoch"' in l]
                    rec["train_seconds"] = rows[-1]["train_seconds_total"] if rows else None
                    rec["epochs_trained"] = len(rows)
                pv = d / "paper_variant.json"
                if pv.exists():
                    rec["peak_gpu_memory_mb"] = json.loads(pv.read_text(encoding="utf-8"))["peak_gpu_memory_mb_this_invocation"]
                net.to("cuda").eval()
                x1 = torch.from_numpy(np.ascontiguousarray(Xk[:1])).cuda()
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    for _ in range(20):
                        net(x1, mask=None)
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    for _ in range(200):
                        net(x1, mask=None)
                    torch.cuda.synchronize()
                rec["single_flow_latency_ms"] = round((time.perf_counter() - t0) / 200 * 1000, 3)
                save(out, rec)
                log(f"  task{t} {v:13s} seed {s}: internal {rec['internal_test']['macro_f1']:.4f}  KDDTest+ {rec['kddtest']['macro_f1']:.4f}")


def stage_report():
    import csv
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((OUT / "eval").glob("task*_seed*.json"))]
    with open(OUT / "deep_baselines_ablations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task", "variant", "seed", "params", "selected_epoch", "val_macro_f1", "internal_test_macro_f1",
                    "kddtest_macro_f1", "kddtest_accuracy", "train_seconds", "peak_gpu_memory_mb", "kddtest_rows_per_s", "single_flow_latency_ms"])
        for r in rows:
            w.writerow([r["task"], r["variant"], r["seed"], r["params"], r["selected_epoch"], r["validation_macro_f1"],
                        r["internal_test"]["macro_f1"], r["kddtest"]["macro_f1"], r["kddtest"]["accuracy"], r.get("train_seconds"),
                        r.get("peak_gpu_memory_mb"), r["kddtest_rows_per_s"], r["single_flow_latency_ms"]])
    by = {(r["task"], r["variant"], r["seed"]): r for r in rows}
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}
    summ = []
    for t in TASKS:
        for v in ["full"] + VARIANTS:
            seeds = [s for s in SEEDS if (t, v, s) in by]
            if not seeds:
                continue
            for metric in ("internal_test", "kddtest"):
                vals = np.array([by[(t, v, s)][metric]["macro_f1"] for s in seeds])
                paired = [s for s in seeds if (t, "full", s) in by]
                diff = np.array([by[(t, v, s)][metric]["macro_f1"] - by[(t, "full", s)][metric]["macro_f1"] for s in paired])
                n = len(diff)
                ci = tcrit.get(n, float("nan")) * diff.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
                summ.append([t, v, metric, len(seeds), round(vals.mean(), 6), round(vals.std(ddof=1), 6) if len(vals) > 1 else "",
                             round(diff.mean(), 6) if n else "", round(ci, 6) if n > 1 else "", n])
    with open(OUT / "deep_summary_paired.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task", "variant", "metric", "n_seeds", "mean_macro_f1", "std_macro_f1", "mean_paired_diff_vs_full",
                    "ci95_half_width_t", "n_paired"])
        w.writerows(summ)
    pf = json.loads((OUT / "preflight.json").read_text(encoding="utf-8")) if (OUT / "preflight.json").exists() else {}
    md = ["# Deep baselines and IDS-MTran ablations: audit record", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `src/deep_experiments.py`.", "",
          "## Protocol",
          "- Data: Gate 2D M1 (NSL-KDD) train/val; internal sealed test `m1_test.npz` (once per new run); official KDDTest+ "
          f"({pf.get('kddtest', {}).get('rows', '?')} rows, SHA-256 `{pf.get('kddtest', {}).get('sha256', '?')}`).",
          f"- KDDTest+ labels: {pf.get('kddtest', {}).get('label_handling', '')}.",
          "- Training: the frozen v2 runners, unchanged; only the network is swapped. One shared recipe, no per-model tuning.",
          "- Seeds 42-46 for every model; full IDS-MTran = the existing M1 runs (same runner and recipe).",
          "- Paired differences: per seed, variant minus full IDS-MTran on the same rows; 95% interval = t(n-1) * sd / sqrt(n). "
          "Seeds measure training variability only; the test rows are shared, so this is not a sampling interval over traffic.", "",
          "## Variants"] + [f"- **{v}**: {d['params_binary']:,} parameters (binary head). {d['note']}" for v, d in pf.get("variants", {}).items()] + [
          "", "## Failed configurations (validation only, never test-evaluated)"] + [f"- **{k}**: {v}" for k, v in FAILED.items()] + [
          "", "## Limitations",
          "- One shared recipe was validated on IDS-MTran (M2); simpler networks might gain from their own tuning, which would "
          "need a separate, validation-only tuning experiment.",
          "- Ablations change capacity as well as structure (see notes), so a score change is not proof of a mechanism.",
          "- KDDTest+ mixes unseen attack types, feature shift and a different class mix; it is one shift, not general transfer."]
    (OUT / "deep_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log(f"REPORT: {len(rows)} evaluated runs -> deep_baselines_ablations.csv, deep_summary_paired.csv, deep_audit.md")


STAGES = {"preflight": stage_preflight, "train": stage_train, "evaluate": stage_evaluate, "report": stage_report}

if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "_train_one":
        _train_one(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), "--resume" in sys.argv)
        sys.exit(0)
    if len(sys.argv) != 2 or sys.argv[1] not in [*STAGES, "all"]:
        raise SystemExit(__doc__)
    for n in (["preflight", "train", "evaluate", "report"] if sys.argv[1] == "all" else [sys.argv[1]]):
        t0 = time.time()
        STAGES[n]()
        log(f"{n} finished in {time.time() - t0:.0f}s")
