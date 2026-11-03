"""
IDS-MTran v2 training runner, Task 1 (binary), generalized across models.

Same recipe and guarantees as the frozen M2 runner
(m2_fp16_fused_experiment_20261022\\src\\bf16_fast_v2\\m2_v2_train.py), parameterized by --model:

  M1  NSL-KDD specialist   (N, 1, 12, 12)
  M2  UNSW-NB15 specialist (N, 1, 15, 15)
  (M3 pooled + availability mask is not wired yet: its forward pass needs the mask input.)

Recipe defaults (validated on M2): BF16 autocast, FP32 params/loss, fused Adam betas (0.99, 0.9999),
peak LR 5e-4 with warmup + cosine decay, global grad-norm clipping 1.0, batch 64, unweighted focal gamma 2.

Guarantees:
  * Only the Gate 2D train/validation NPZs (SHA-256 pinned to the Gate 2D manifest) and the Gate 3J
    model/engine source are used. Never loads historical checkpoints; never touches sealed test data.
  * Reproducible per-epoch order: np.random.default_rng(SEED + epoch).permutation(N).
  * Atomic recovery checkpoints (timer, epoch end, Ctrl+C) with model, optimizer, scheduler, RNG,
    cursor, early-stopping state and history; previous good checkpoint kept as recovery_prev.pt.
  * --resume only accepts this run's own checkpoint with an identical identity.
  * Selection rule (declared before training): best.pt = highest full-validation macro-F1
    (exact ties -> lower validation loss); early stop after --patience epochs without +--min-delta.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import torch

FRAMEWORK = Path(r"C:\IDS_task1_binary\ids_v2_framework")
IMPL = Path(r"C:\IDS_task1_binary\phase3_stage1_binary_runs\gate3j_engine_remediation_20261021_100227\implementation")
DATA = Path(r"C:\IDS_task1_binary\phase2_gate2d_materialized_r2")
TASK = "task1_binary"
SEED = 42
GAMMA = 2.0
CHECKPOINT_SCHEMA = 2

MODELS = {
    "M1": {"dataset": "NSL-KDD", "shape": (1, 12, 12), "builder": "build_m1",
           "train": ("m1_train.npz", "f16a9104805fbb25daa9793405d41712dc208a73886b6c06fcb130ea329d7c23"),
           "val": ("m1_val.npz", "9f059c0ae4c4cd103bbfe7f44b5384a13be90834ed658a0b32c4b300ad907565")},
    "M2": {"dataset": "UNSW-NB15", "shape": (1, 15, 15), "builder": "build_m2",
           "train": ("m2_train.npz", "8b0b71bb72aff1d30f6b1c1d8a0fb2c2070ce5718766be454b8e6218b7b74445"),
           "val": ("m2_val.npz", "2f9a84d258d1633d7ac3a2fa8c0952f15067408977927ac16c9acd7fae9209ee")},
}

sys.path.insert(0, str(IMPL))
import ids_mtran_binary_gj as arch  # noqa: E402
from binary_train_engine_gj import focal_loss_binary  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path, shape):
    with np.load(path, allow_pickle=False) as z:
        X = np.ascontiguousarray(z["X"], dtype=np.float32)
        y = np.asarray(z["y"], dtype=np.int64)
    if X.shape[1:] != shape or len(X) != len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError(f"Unexpected data in {path.name}: {X.shape} {y.shape}")
    return X, y


def metrics(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    r = lambda a, b: a / b if b else 0.0
    f1m, f1n = r(2*tp, 2*tp+fp+fn), r(2*tn, 2*tn+fn+fp)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "accuracy": round(r(tp+tn, len(y)), 6),
            "precision_malicious": round(r(tp, tp+fp), 6), "recall_malicious": round(r(tp, tp+fn), 6),
            "f1_malicious": round(f1m, 6), "precision_normal": round(r(tn, tn+fn), 6),
            "recall_normal": round(r(tn, tn+fp), 6), "f1_normal": round(f1n, 6),
            "macro_f1": round((f1m + f1n) / 2, 6), "fpr": round(r(fp, fp+tn), 6),
            "pred_malicious_frac": round(float((pred == 1).mean()), 6)}


def evaluate(model, X, y, device):
    model.eval()
    parts = []
    with torch.no_grad():
        for s in range(0, len(y), 1024):
            xb = torch.from_numpy(X[s:s+1024]).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                parts.append(model(xb, mask=None).float())
        logits = torch.cat(parts)
        vloss = float(focal_loss_binary(logits, torch.from_numpy(y).to(device), gamma=GAMMA, alpha=None))
    model.train()
    if not math.isfinite(vloss):
        raise FloatingPointError("Non-finite validation loss.")
    return {"val_loss": round(vloss, 6), **metrics(y, logits.argmax(1).cpu().numpy())}


def capture_rng():
    # Plain Python/tensor types only, so the checkpoint loads with weights_only=True.
    ps = random.getstate(); ns = np.random.get_state()
    return {"python": [int(ps[0]), [int(x) for x in ps[1]], ps[2]],
            "numpy": [str(ns[0]), [int(x) for x in ns[1].tolist()], int(ns[2]), int(ns[3]), float(ns[4])],
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(s):
    p = s["python"]; random.setstate((p[0], tuple(p[1]), p[2]))
    n = s["numpy"]; np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(s["torch"]); torch.cuda.set_rng_state_all(s["cuda"])


def atomic_save(obj, path: Path, keep_prev: bool):
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as f:
            torch.save(obj, f); f.flush(); os.fsync(f.fileno())
        if keep_prev and path.exists():
            os.replace(path, path.with_name(path.stem.replace("_latest", "") + "_prev.pt"))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_json(obj, path: Path):
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def lr_lambda_factory(schedule, total_steps, warmup, min_frac):
    def f(step):
        if schedule == "constant":
            return 1.0
        if step < warmup:
            return (step + 1) / warmup
        prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * prog))
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--run-name", required=True, help="Folder name under runs\\task1_binary\\<model>\\train_<name>")
    ap.add_argument("--resume", action="store_true", help="Resume this run's own recovery_latest.pt")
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
    ap.add_argument("--monitor-every", type=int, default=2000, help="Batches between monitor evals on <=50k val rows (0 = off)")
    ap.add_argument("--save-every-min", type=float, default=10.0)
    ap.add_argument("--max-batches", type=int, default=0, help="Stop this invocation after N batches (trial/resume test)")
    args = ap.parse_args()
    spec = MODELS[args.model]

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 GPU required.")
    device = torch.device("cuda")
    experiment_id = f"{args.model.lower()}_bf16_v2"
    run_dir = FRAMEWORK / "runs" / TASK / args.model / f"train_{args.run_name}"
    ckpt = run_dir / "recovery_latest.pt"
    if args.resume:
        if not ckpt.is_file():
            raise FileNotFoundError(f"No recovery checkpoint for this run: {ckpt}")
    elif run_dir.exists():
        raise FileExistsError(f"Run folder exists; use --resume or a new --run-name: {run_dir}")

    print("Checking data identity (SHA-256)...", flush=True)
    train_path, val_path = DATA / spec["train"][0], DATA / spec["val"][0]
    th, vh = sha256(train_path), sha256(val_path)
    if th != spec["train"][1] or vh != spec["val"][1]:
        raise RuntimeError("Train/validation SHA-256 mismatch with the Gate 2D manifest; refusing to train.")
    model_sha = sha256(IMPL / "ids_mtran_binary_gj.py")
    identity = {"experiment_id": experiment_id, "task": TASK, "schema": CHECKPOINT_SCHEMA, "model": args.model,
                "dataset": spec["dataset"], "input_shape": list(spec["shape"]),
                "model_source_sha256": model_sha, "train_sha256": th, "val_sha256": vh,
                "precision": "bf16_autocast_fp32_params_fp32_loss", "optimizer": "Adam(fused)",
                "lr": args.lr, "betas": [0.99, 0.9999], "weight_decay": 0.0, "clip": args.clip,
                "batch": args.batch, "seed": SEED, "loss": "focal gamma=2 alpha=None",
                "lr_schedule": args.lr_schedule, "warmup_batches": args.warmup_batches,
                "min_lr_frac": args.min_lr_frac, "epochs": args.epochs,
                "shuffle": "np.random.default_rng(SEED + epoch).permutation(N)",
                "selection": f"max full-val macro-F1, ties -> lower val loss; patience={args.patience}, min_delta={args.min_delta}"}

    Xt, yt = load(train_path, spec["shape"]); Xv, yv = load(val_path, spec["shape"])
    mi = np.sort(np.random.RandomState(1042).choice(len(yv), min(50000, len(yv)), replace=False))
    Xm, ym = np.ascontiguousarray(Xv[mi]), yv[mi]
    n_batches = (len(yt) + args.batch - 1) // args.batch
    total_steps = args.epochs * n_batches

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    model = getattr(arch, spec["builder"])().to(device).float()
    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=args.lr, betas=(0.99, 0.9999), weight_decay=0.0, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda_factory(args.lr_schedule, total_steps, args.warmup_batches, args.min_lr_frac))

    st = {"epoch": 1, "next_batch": 0, "global_step": 0, "epoch_loss_sum": 0.0, "epoch_samples": 0,
          "best_macro_f1": -1.0, "best_val_loss": float("inf"), "best_epoch": 0,
          "patience_ref": -1.0, "bad_epochs": 0, "history": [], "monitor": [], "train_seconds": 0.0}
    if args.resume:
        rec = torch.load(ckpt, map_location="cpu", weights_only=True)
        if rec.get("identity") != identity:
            diff = {k for k in identity if rec.get("identity", {}).get(k) != identity[k]}
            raise RuntimeError(f"Recovery identity mismatch on {sorted(diff)}; refusing to resume.")
        model.load_state_dict(rec["model"], strict=True)
        opt.load_state_dict(rec["optimizer"]); sched.load_state_dict(rec["scheduler"])
        restore_rng(rec["rng"]); st = rec["state"]
        print(f"RESUMED epoch={st['epoch']} next_batch={st['next_batch']}/{n_batches} "
              f"global_step={st['global_step']}", flush=True)
    else:
        run_dir.mkdir(parents=True)
        atomic_json({"identity": identity, "created": time.strftime("%Y-%m-%d %H:%M:%S")}, run_dir / "run_identity.json")

    log_path = run_dir / "train_log.jsonl"

    def log(row):
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def save_recovery(reason):
        atomic_save({"identity": identity, "model": model.state_dict(), "optimizer": opt.state_dict(),
                     "scheduler": sched.state_dict(), "rng": capture_rng(), "state": st,
                     "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": reason}, ckpt, keep_prev=True)
        print(f"RECOVERY_SAVED reason={reason} epoch={st['epoch']} next_batch={st['next_batch']}", flush=True)

    print(f"RUN={run_dir}\nRECIPE model={args.model} batch={args.batch} lr={args.lr} clip={args.clip} "
          f"schedule={args.lr_schedule} epochs={args.epochs} batches/epoch={n_batches}", flush=True)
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
            if st["next_batch"] == 0:
                print(f"EPOCH {ep} start; first row ids {order[:3].tolist()}", flush=True)
            else:
                ids = order[st['next_batch']*args.batch:(st['next_batch']+1)*args.batch]
                print(f"EPOCH {ep} continuing at batch {st['next_batch']}; row ids {ids[:3].tolist()}", flush=True)
            torch.cuda.synchronize(); seg = time.perf_counter()
            while st["next_batch"] < n_batches:
                b = st["next_batch"]
                ix = order[b*args.batch:(b+1)*args.batch]
                xb = torch.from_numpy(Xt[ix]).to(device, non_blocking=True)
                yb = torch.from_numpy(yt[ix]).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(xb, mask=None)
                loss = focal_loss_binary(logits.float(), yb, gamma=GAMMA, alpha=None)
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(params, args.clip, foreach=True)
                if not bool((torch.isfinite(loss.detach()) & torch.isfinite(gnorm)).item()):
                    raise FloatingPointError(f"Non-finite loss/gradient at epoch {ep} batch {b}; "
                                             "last good recovery checkpoint is unchanged.")
                opt.step(); sched.step()
                # Loss is accumulated on the GPU and only read at log points (no extra per-batch sync).
                loss_win += loss.detach() * len(ix); gmax = torch.maximum(gmax, gnorm.detach())
                st["next_batch"] = b + 1; st["global_step"] += 1; done_this_call += 1
                win_n += len(ix); st["epoch_samples"] += len(ix)
                last_batch_of_call = bool(args.max_batches and done_this_call >= args.max_batches)

                if st["next_batch"] % args.log_every == 0 or st["next_batch"] == n_batches or last_batch_of_call:
                    torch.cuda.synchronize(); now = time.perf_counter(); st["train_seconds"] += now - seg; seg = now
                    wsum = float(loss_win); wl = wsum / max(win_n, 1)
                    st["epoch_loss_sum"] += wsum; win_n = 0
                    row = {"type": "train", "epoch": ep, "batch": st["next_batch"], "global_step": st["global_step"],
                           "window_loss": round(wl, 6), "window_max_grad_norm": round(float(gmax), 4),
                           "lr": opt.param_groups[0]["lr"],
                           "samples_per_sec": round(st["global_step"] * args.batch / max(st["train_seconds"], 1e-9), 1)}
                    log(row); loss_win.zero_(); gmax.zero_()
                    print(f"E{ep} {st['next_batch']}/{n_batches} loss={wl:.5f} gmax={row['window_max_grad_norm']:.3f} "
                          f"lr={row['lr']:.2e} {row['samples_per_sec']:.0f}/s", flush=True)
                if args.monitor_every and st["next_batch"] % args.monitor_every == 0 and st["next_batch"] != n_batches:
                    m = {"type": "monitor", "epoch": ep, "batch": st["next_batch"], **evaluate(model, Xm, ym, device)}
                    st["monitor"].append(m); log(m)
                    print(f"  MONITOR macroF1={m['macro_f1']:.4f} P_mal={m['precision_malicious']:.4f} "
                          f"R_mal={m['recall_malicious']:.4f} FPR={m['fpr']:.4f}", flush=True)
                    torch.cuda.synchronize(); seg = time.perf_counter()
                if time.time() - last_save >= args.save_every_min * 60:
                    save_recovery("timer"); last_save = time.time()
                    torch.cuda.synchronize(); seg = time.perf_counter()
                if last_batch_of_call:
                    stop_reason = f"max_batches={args.max_batches}"
                    break
            if stop_reason:
                break

            # Epoch end: full validation, selection, early stopping.
            v = evaluate(model, Xv, yv, device)
            row = {"type": "epoch", "epoch": ep, "train_loss": round(st["epoch_loss_sum"] / max(st["epoch_samples"], 1), 6),
                   "train_seconds_total": round(st["train_seconds"], 1), **v}
            st["history"].append(row); log(row)
            print("EPOCH_RESULT " + json.dumps(row), flush=True)
            f1 = v["macro_f1"]
            if f1 > st["best_macro_f1"] or (f1 == st["best_macro_f1"] and v["val_loss"] < st["best_val_loss"]):
                st.update(best_macro_f1=f1, best_val_loss=v["val_loss"], best_epoch=ep)
                atomic_save({"identity": identity, "epoch": ep, "model": model.state_dict(), "val": v},
                            run_dir / "best.pt", keep_prev=False)
                print(f"BEST updated: epoch {ep} macroF1={f1:.5f}", flush=True)
            if f1 > st["patience_ref"] + args.min_delta:
                st["patience_ref"] = f1; st["bad_epochs"] = 0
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
        # A Ctrl+C landing between opt.step() and the cursor update can repeat at most one batch on resume.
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
