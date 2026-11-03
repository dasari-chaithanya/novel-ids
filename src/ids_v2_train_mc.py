"""
IDS-MTran v2, Task 2 (multiclass) runner for M1 / M2 / M3. Task 1 code and artifacts are untouched.

Labels: V2 6-class taxonomy (0 Normal, 1 DoS/DDoS, 2 Recon, 3 Exploits, 4 Backdoors, 5 Generic/Fuzzers) from
SHA-pinned sidecars (task2_labels/*.npy) aligned row-for-row with the Gate 2D npz partitions.
  M1  NSL-KDD   (1,12,12)  4-class head (classes 0-3; 4 and 5 have no NSL support and are reported N/A)
  M2  UNSW-NB15 (1,15,15)  6-class head
  M3  pooled    9x9 grid of the 12 V2 features, 6-class head; B1 (X only, primary) or B2 (X + mask)
Sampling: natural prevalence for every model, reshuffled per epoch with default_rng(SEED + epoch).
Recipe (v2, as Task 1): BF16 autocast, FP32 params/loss, fused Adam (0.99, 0.9999), peak LR 5e-4 warmup+cosine,
grad-norm clip 1.0, batch 64, focal loss gamma=2 (multiclass, unweighted), 10 epochs.
Selection (declared before training): best.pt = highest full-validation macro-F1 over classes with validation
support (ties -> lower validation loss); early stop after 3 epochs without +0.001. Per-class, per-source and
attack-vs-normal metrics are logged, never selected on. Sealed test data is never read by this runner.
"""
from __future__ import annotations
import argparse, json, math, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids_v2_train import (DATA, FRAMEWORK, IMPL, SEED, CHECKPOINT_SCHEMA, MODELS as T1_MODELS, arch, sha256,  # noqa: E402
                          capture_rng, restore_rng, atomic_save, atomic_json, lr_lambda_factory)
from ids_v2_train_m3 import TRAIN as M3_TRAIN, VAL as M3_VAL, load_m3, to_grid  # noqa: E402

TASK = "task2_multiclass"
GAMMA = 2.0
CLASSES = ["Normal", "DoS/DDoS", "Recon", "Exploits", "Backdoors", "Generic/Fuzzers"]
LABELS = FRAMEWORK / "task2_labels"
SPECS = {
    "M1": {"n_classes": 4, "side": 12, "train": T1_MODELS["M1"]["train"], "val": T1_MODELS["M1"]["val"], "shape": (1, 12, 12)},
    "M2": {"n_classes": 6, "side": 15, "train": T1_MODELS["M2"]["train"], "val": T1_MODELS["M2"]["val"], "shape": (1, 15, 15)},
    "M3": {"n_classes": 6, "side": 9, "train": M3_TRAIN, "val": M3_VAL, "shape": None},
}


def focal_multiclass(logits, target, gamma=GAMMA):
    if logits.dim() != 2 or target.dim() != 1 or target.dtype != torch.long or len(target) != len(logits):
        raise ValueError(f"bad shapes/dtype: logits {tuple(logits.shape)} target {tuple(target.shape)} {target.dtype}")
    ce = F.cross_entropy(logits, target, reduction="none")
    return ((1.0 - torch.exp(-ce)) ** gamma * ce).mean()


def metrics_mc(y, pred, n_classes):
    """Per-class P/R/F1 with support; classes without support in y are N/A and excluded from macro averages."""
    y = np.asarray(y, dtype=np.int64); pred = np.asarray(pred, dtype=np.int64)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    per, f1s, wsum = {}, [], 0.0
    for k in range(n_classes):
        sup = int(cm[k].sum()); tp = int(cm[k, k]); pc = int(cm[:, k].sum())
        if sup == 0:
            per[CLASSES[k]] = {"support": 0, "predicted": pc, "precision": None, "recall": None, "f1": None, "note": "N/A (no support)"}
            continue
        p = tp / pc if pc else 0.0; r = tp / sup; f = 2 * p * r / (p + r) if p + r else 0.0
        per[CLASSES[k]] = {"support": sup, "predicted": pc, "precision": round(p, 6), "recall": round(r, 6), "f1": round(f, 6)}
        f1s.append(f); wsum += f * sup
    atk_t, atk_p = y != 0, pred != 0
    tp = int((atk_t & atk_p).sum()); fp = int((~atk_t & atk_p).sum()); fn = int((atk_t & ~atk_p).sum()); tn = int((~atk_t & ~atk_p).sum())
    rr = lambda a, b: round(a / b, 6) if b else None
    return {"accuracy": round(float((y == pred).mean()), 6), "macro_f1": round(float(np.mean(f1s)), 6),
            "weighted_f1": round(wsum / len(y), 6), "supported_classes": len(f1s), "per_class": per,
            "confusion_matrix": cm.tolist(),
            "attack_vs_normal": {"precision": rr(tp, tp + fp), "recall": rr(tp, tp + fn), "fpr": rr(fp, fp + tn),
                                 "tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def is_better(f1, vloss, best_f1, best_vloss):
    return f1 > best_f1 or (f1 == best_f1 and vloss < best_vloss)


def load_labels(model, part, rows):
    man = json.loads((LABELS / "task2_labels_manifest.json").read_text(encoding="utf-8"))
    name = f"{model.lower()}_{part}_y6.npy"
    path = LABELS / name
    if sha256(path) != man["files"][name]["sha256"]:
        raise RuntimeError(f"Label sidecar SHA mismatch: {name}")
    y6 = np.load(path)
    if len(y6) != rows:
        raise RuntimeError(f"Label sidecar row count mismatch: {name}")
    return y6, man["files"][name]["sha256"]


def load_partition(model, part, spec):
    fname, fsha = spec[part]
    if sha256(DATA / fname) != fsha:
        raise RuntimeError(f"{fname} SHA-256 mismatch with the Gate 2D manifest")
    if model == "M3":
        X, M, ybin, src = load_m3(DATA / fname)
    else:
        with np.load(DATA / fname, allow_pickle=False) as z:
            X = np.ascontiguousarray(z["X"], dtype=np.float32); ybin = np.asarray(z["y"], dtype=np.int64)
        if X.shape[1:] != spec["shape"]:
            raise ValueError(f"Unexpected shape {X.shape}")
        M, src = None, np.full(len(ybin), 0 if model == "M1" else 1, dtype=np.int8)
    y6, ysha = load_labels(model, part, len(ybin))
    if not np.all((y6 == 0) == (ybin == 0)):
        raise RuntimeError("Multiclass labels disagree with binary y")
    if y6.max() >= spec["n_classes"]:
        raise RuntimeError(f"Label {y6.max()} outside the {spec['n_classes']}-class head")
    return X, M, y6, src, fsha, ysha


def make_inputs(model, X, M, ix, device, mask_mode):
    xb = torch.from_numpy(X[ix]).to(device, non_blocking=True)
    if model != "M3":
        return xb, None
    mb = to_grid(torch.from_numpy(M[ix]).to(device, non_blocking=True).float()) if mask_mode == "mask" else None
    return to_grid(xb), mb


def evaluate(model_id, model, X, M, y, src, device, n_classes, mask_mode):
    model.eval()
    parts = []
    with torch.no_grad():
        for s in range(0, len(y), 2048):
            xb, mb = make_inputs(model_id, X, M, np.arange(s, min(s + 2048, len(y))), device, mask_mode)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                parts.append(model(xb, mask=mb).float())
        logits = torch.cat(parts)
        vloss = float(focal_multiclass(logits, torch.from_numpy(y).to(device)))
    model.train()
    if not math.isfinite(vloss):
        raise FloatingPointError("Non-finite validation loss.")
    pred = logits.argmax(1).cpu().numpy()
    out = {"val_loss": round(vloss, 6), **metrics_mc(y, pred, n_classes)}
    if model_id == "M3":
        for name, code in (("nsl", 0), ("unsw", 1)):
            s = src == code
            out[name] = {"rows": int(s.sum()), **metrics_mc(y[s], pred[s], n_classes)}
    return out


def build_model(model_id, mask_mode, n_classes):
    in_ch = 2 if (model_id == "M3" and mask_mode == "mask") else 1
    return arch.IDSMTranBinary(side=SPECS[model_id]["side"], in_channels=in_ch, n_classes=n_classes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(SPECS))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--mask-mode", choices=["ones", "mask"], default="ones", help="M3 only: ones = B1 primary, mask = B2")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--lr-schedule", choices=["constant", "warmup_cosine"], default="warmup_cosine")
    ap.add_argument("--warmup-batches", type=int, default=1000)
    ap.add_argument("--min-lr-frac", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--min-delta", type=float, default=0.001)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--monitor-every", type=int, default=2000)
    ap.add_argument("--save-every-min", type=float, default=10.0)
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true",
                    help="Deterministic kernels (math attention, deterministic algorithms; warns on any op without one)")
    args = ap.parse_args()
    if args.deterministic:
        import os, warnings
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.use_deterministic_algorithms(True, warn_only=True)
        warnings.filterwarnings("always", message=".*deterministic.*")
    spec, mid = SPECS[args.model], args.model
    ncls = spec["n_classes"]
    if mid != "M3" and args.mask_mode != "ones":
        raise ValueError("--mask-mode applies to M3 only")

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 GPU required.")
    device = torch.device("cuda")
    run_dir = FRAMEWORK / "runs" / TASK / mid / f"train_{args.run_name}"
    ckpt = run_dir / "recovery_latest.pt"
    if args.resume:
        if not ckpt.is_file():
            raise FileNotFoundError(f"No recovery checkpoint for this run: {ckpt}")
    elif run_dir.exists():
        raise FileExistsError(f"Run folder exists; use --resume or a new --run-name: {run_dir}")

    print("Checking data and label identity (SHA-256)...", flush=True)
    Xt, Mt, yt, st_src, tsha, tysha = load_partition(mid, "train", spec)
    Xv, Mv, yv, sv, vsha, vysha = load_partition(mid, "val", spec)
    identity = {"experiment_id": f"{mid.lower()}_mc_bf16_v2", "task": TASK, "schema": CHECKPOINT_SCHEMA, "model": mid,
                "n_classes": ncls, "classes": CLASSES[:ncls], "mask_mode": args.mask_mode if mid == "M3" else None,
                "variant": ("B1" if args.mask_mode == "ones" else "B2") if mid == "M3" else None,
                "model_source_sha256": sha256(IMPL / "ids_mtran_binary_gj.py"), "train_sha256": tsha, "val_sha256": vsha,
                "train_labels_sha256": tysha, "val_labels_sha256": vysha, "sampler": "natural, default_rng(SEED + epoch)",
                "precision": "bf16_autocast_fp32_params_fp32_loss", "optimizer": "Adam(fused)", "lr": args.lr,
                "betas": [0.99, 0.9999], "weight_decay": 0.0, "clip": args.clip, "batch": args.batch, "seed": SEED,
                "loss": "multiclass focal gamma=2, unweighted", "lr_schedule": args.lr_schedule,
                "warmup_batches": args.warmup_batches, "min_lr_frac": args.min_lr_frac, "epochs": args.epochs,
                "deterministic_kernels": bool(args.deterministic),
                "selection": f"max full-val macro-F1 over supported classes, ties -> lower val loss; "
                             f"patience={args.patience}, min_delta={args.min_delta}"}

    mi = np.sort(np.random.RandomState(1042).choice(len(yv), min(50000, len(yv)), replace=False))
    Xm, ym, sm = Xv[mi], yv[mi], sv[mi]
    Mm = Mv[mi] if Mv is not None else None
    n_batches = (len(yt) + args.batch - 1) // args.batch
    total_steps = args.epochs * n_batches

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    model = build_model(mid, args.mask_mode, ncls).to(device).float()
    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=args.lr, betas=(0.99, 0.9999), weight_decay=0.0, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(args.lr_schedule, total_steps, args.warmup_batches, args.min_lr_frac))

    st = {"epoch": 1, "next_batch": 0, "global_step": 0, "epoch_loss_sum": 0.0, "epoch_samples": 0,
          "best_macro_f1": -1.0, "best_val_loss": float("inf"), "best_epoch": 0, "patience_ref": -1.0,
          "bad_epochs": 0, "history": [], "monitor": [], "train_seconds": 0.0}
    if args.resume:
        rec = torch.load(ckpt, map_location="cpu", weights_only=True)
        if rec.get("identity") != identity:
            diff = {k for k in identity if rec.get("identity", {}).get(k) != identity[k]}
            raise RuntimeError(f"Recovery identity mismatch on {sorted(diff)}; refusing to resume.")
        model.load_state_dict(rec["model"], strict=True)
        opt.load_state_dict(rec["optimizer"]); sched.load_state_dict(rec["scheduler"])
        restore_rng(rec["rng"]); st = rec["state"]
        print(f"RESUMED epoch={st['epoch']} next_batch={st['next_batch']}/{n_batches} global_step={st['global_step']}", flush=True)
    else:
        run_dir.mkdir(parents=True)
        atomic_json({"identity": identity, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "train_class_counts": {CLASSES[k]: int((yt == k).sum()) for k in range(ncls)},
                     "val_class_counts": {CLASSES[k]: int((yv == k).sum()) for k in range(ncls)}},
                    run_dir / "run_identity.json")

    log_path = run_dir / "train_log.jsonl"

    def log(row):
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def save_recovery(reason):
        atomic_save({"identity": identity, "model": model.state_dict(), "optimizer": opt.state_dict(),
                     "scheduler": sched.state_dict(), "rng": capture_rng(), "state": st,
                     "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": reason}, ckpt, keep_prev=True)
        print(f"RECOVERY_SAVED reason={reason} epoch={st['epoch']} next_batch={st['next_batch']}", flush=True)

    def short(v):
        pc = " ".join(f"{k.split('/')[0]}={c['f1']:.3f}" for k, c in v["per_class"].items() if c["f1"] is not None)
        return f"macroF1={v['macro_f1']:.4f} acc={v['accuracy']:.4f} | {pc}"

    print(f"RUN={run_dir}\nRECIPE model={mid} n_classes={ncls} variant={identity['variant']} sampler=natural batch={args.batch} "
          f"lr={args.lr} clip={args.clip} schedule={args.lr_schedule} epochs={args.epochs} batches/epoch={n_batches}\n"
          f"TRAIN_CLASSES " + json.dumps({CLASSES[k]: int((yt == k).sum()) for k in range(ncls)}), flush=True)
    model.train()
    done_this_call = 0
    last_save = time.time()
    loss_win = torch.zeros((), device=device); gmax = torch.zeros((), device=device)
    win_n = 0
    stop_reason = None
    try:
        while st["epoch"] <= args.epochs:
            ep = st["epoch"]
            order = np.random.default_rng(SEED + ep).permutation(len(yt))
            print(f"EPOCH {ep} {'start' if st['next_batch'] == 0 else 'continuing at batch ' + str(st['next_batch'])}", flush=True)
            torch.cuda.synchronize(); seg = time.perf_counter()
            while st["next_batch"] < n_batches:
                b = st["next_batch"]
                ix = order[b*args.batch:(b+1)*args.batch]
                xb, mb = make_inputs(mid, Xt, Mt, ix, device, args.mask_mode)
                yb = torch.from_numpy(yt[ix]).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(xb, mask=mb)
                loss = focal_multiclass(logits.float(), yb)
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(params, args.clip, foreach=True)
                if not bool((torch.isfinite(loss.detach()) & torch.isfinite(gnorm)).item()):
                    raise FloatingPointError(f"Non-finite loss/gradient at epoch {ep} batch {b}; last good recovery checkpoint is unchanged.")
                opt.step(); sched.step()
                loss_win += loss.detach() * len(ix); gmax = torch.maximum(gmax, gnorm.detach())
                st["next_batch"] = b + 1; st["global_step"] += 1; done_this_call += 1
                win_n += len(ix); st["epoch_samples"] += len(ix)
                last_batch_of_call = bool(args.max_batches and done_this_call >= args.max_batches)
                if st["next_batch"] % args.log_every == 0 or st["next_batch"] == n_batches or last_batch_of_call:
                    torch.cuda.synchronize(); now = time.perf_counter(); st["train_seconds"] += now - seg; seg = now
                    wsum = float(loss_win); wl = wsum / max(win_n, 1)
                    st["epoch_loss_sum"] += wsum; win_n = 0
                    row = {"type": "train", "epoch": ep, "batch": st["next_batch"], "global_step": st["global_step"],
                           "window_loss": round(wl, 6), "window_max_grad_norm": round(float(gmax), 4), "lr": opt.param_groups[0]["lr"],
                           "samples_per_sec": round(st["global_step"] * args.batch / max(st["train_seconds"], 1e-9), 1)}
                    log(row); loss_win.zero_(); gmax.zero_()
                    print(f"E{ep} {st['next_batch']}/{n_batches} loss={wl:.5f} gmax={row['window_max_grad_norm']:.3f} "
                          f"lr={row['lr']:.2e} {row['samples_per_sec']:.0f}/s", flush=True)
                if args.monitor_every and st["next_batch"] % args.monitor_every == 0 and st["next_batch"] != n_batches:
                    m = {"type": "monitor", "epoch": ep, "batch": st["next_batch"],
                         **evaluate(mid, model, Xm, Mm, ym, sm, device, ncls, args.mask_mode)}
                    st["monitor"].append(m); log(m)
                    print("  MONITOR " + short(m), flush=True)
                    torch.cuda.synchronize(); seg = time.perf_counter()
                if time.time() - last_save >= args.save_every_min * 60:
                    save_recovery("timer"); last_save = time.time()
                    torch.cuda.synchronize(); seg = time.perf_counter()
                if last_batch_of_call:
                    stop_reason = f"max_batches={args.max_batches}"
                    break
            if stop_reason:
                break

            v = evaluate(mid, model, Xv, Mv, yv, sv, device, ncls, args.mask_mode)
            row = {"type": "epoch", "epoch": ep, "train_loss": round(st["epoch_loss_sum"] / max(st["epoch_samples"], 1), 6),
                   "train_seconds_total": round(st["train_seconds"], 1), **v}
            st["history"].append(row); log(row)
            print(f"EPOCH_RESULT epoch={ep} val_loss={v['val_loss']:.5f} " + short(v), flush=True)
            if is_better(v["macro_f1"], v["val_loss"], st["best_macro_f1"], st["best_val_loss"]):
                st.update(best_macro_f1=v["macro_f1"], best_val_loss=v["val_loss"], best_epoch=ep)
                atomic_save({"identity": identity, "epoch": ep, "model": model.state_dict(), "val": v}, run_dir / "best.pt", keep_prev=False)
                print(f"BEST updated: epoch {ep} macroF1={v['macro_f1']:.5f}", flush=True)
            if v["macro_f1"] > st["patience_ref"] + args.min_delta:
                st["patience_ref"] = v["macro_f1"]; st["bad_epochs"] = 0
            else:
                st["bad_epochs"] += 1
            st.update(epoch=ep + 1, next_batch=0, epoch_loss_sum=0.0, epoch_samples=0)
            save_recovery("epoch_end"); last_save = time.time()
            if st["bad_epochs"] >= args.patience:
                stop_reason = f"early_stop: {st['bad_epochs']} epochs without +{args.min_delta} macro-F1"
                break
        else:
            stop_reason = "epochs_completed"
    except KeyboardInterrupt:
        st["epoch_loss_sum"] += float(loss_win)
        stop_reason = "interrupted (Ctrl+C)"
    if stop_reason and not stop_reason.startswith(("early_stop", "epochs_completed")):
        save_recovery(stop_reason)

    report = {"identity": identity, "stop_reason": stop_reason, "state_summary": {
        k: st[k] for k in ("epoch", "next_batch", "global_step", "best_macro_f1", "best_epoch", "bad_epochs", "train_seconds")},
        "history": st["history"], "monitor": st["monitor"]}
    atomic_json(report, run_dir / f"report_{time.strftime('%Y%m%d_%H%M%S')}.json")
    print(f"STOP: {stop_reason}. Best epoch {st['best_epoch']} macroF1={st['best_macro_f1']:.5f}. RUN={run_dir}", flush=True)


if __name__ == "__main__":
    main()
