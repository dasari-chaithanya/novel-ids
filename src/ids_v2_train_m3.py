"""
IDS-MTran v2, Task 1 (binary): M3 pooled cross-dataset runner (NSL-KDD + UNSW-NB15, V2 12-feature schema).

Data contract (Gate 2D, frozen Phase 1 spec §E): X (N,12) float32 in [0,1], availability mask M (N,12) uint8
(NSL [1,1,1,1,1,1,1,1,1,0,0,1], UNSW all ones, M==0 -> X==0), y in {0,1}, ds in {nsl, unsw}. Features are placed
row-major in cells 0..11 of a 9x9 grid; cells 12..80 are structural zero padding (mask 0).

Mask modes (spec §E.4):
  ones  B1, primary baseline: single-channel (B,1,9,9) X only; the model never sees M.
  mask  B2, ablation: two-channel (B,2,9,9), channel 1 = true M. M is source-constant (a perfect dataset
        indicator), so any B2 gain may be a dataset fingerprint; per-source metrics are always reported.

Sampler (spec §E.5): equal25 source x class quota sampler (nsl0, nsl1, unsw0, unsw1 = batch/4 each),
per-stratum generators seeded by BLAKE2b seed64(stratum, epoch_index, reshuffle_counter), wrap-reshuffle
on exhaustion, epoch length ceil(train_rows / batch). --sampler natural is the declared alternative.

Recipe and guarantees otherwise identical to ids_v2_train.py (BF16, fused Adam, warmup+cosine 5e-4, clip 1.0,
atomic recovery, identity-checked resume, best.pt by full-validation pooled macro-F1, per-source metrics logged).
"""
from __future__ import annotations
import argparse, hashlib, json, math, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids_v2_train import (DATA, FRAMEWORK, IMPL, SEED, GAMMA, CHECKPOINT_SCHEMA, TASK, arch, focal_loss_binary,  # noqa: E402
                          sha256, metrics, capture_rng, restore_rng, atomic_save, atomic_json, lr_lambda_factory)

TRAIN = ("m3_train.npz", "667c815b070b7f3f559c915b46ad531fbe94f3326eb45266366e7013deabe329")
VAL = ("m3_val.npz", "2acf0130dc7abca85dbe20d9c30b24ece3a75b1b86de4f29e81e88d0696cc65b")
NSL_MASK = [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1]
STRATA = ("nsl0", "nsl1", "unsw0", "unsw1")
SAMPLER_TAG = "t1-m3-quota-sampler-v1"


def load_m3(path):
    with np.load(path, allow_pickle=False) as z:
        X = np.ascontiguousarray(z["X"], dtype=np.float32)
        M = np.ascontiguousarray(z["M"], dtype=np.uint8)
        y = np.asarray(z["y"], dtype=np.int64)
        ds = np.asarray(z["ds"])
    src = (ds == b"unsw").astype(np.int8)  # 0 = nsl, 1 = unsw
    if X.shape[1:] != (12,) or M.shape != X.shape or len(y) != len(X) or not np.isin(y, [0, 1]).all():
        raise ValueError(f"Unexpected M3 data in {path.name}")
    if not set(np.unique(ds).tolist()) <= {b"nsl", b"unsw"}:
        raise ValueError("Unexpected source tag")
    if not (np.all(M[src == 0] == NSL_MASK) and np.all(M[src == 1] == 1) and np.all(X[M == 0] == 0)):
        raise ValueError("Mask contract violated")
    return X, M, y, src


def to_grid(t12):
    return F.pad(t12, (0, 81 - 12)).view(-1, 1, 9, 9)


def seed64(stratum, epoch_index, counter, policy):
    payload = b"\x1f".join(s.encode("utf-8") for s in (SAMPLER_TAG, str(SEED), policy, stratum, str(epoch_index), str(counter)))
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little", signed=False)


class QuotaSampler:
    """equal25 quota sampler; state = (epoch_index, per-stratum reshuffle counter and position)."""

    def __init__(self, strata_idx, batch, policy, epoch_index, state=None):
        self.idx, self.policy, self.epoch_index = strata_idx, policy, epoch_index
        self.quota = {s: batch // 4 for s in STRATA}
        self.state = state or {s: {"counter": 0, "pos": 0} for s in STRATA}
        self.events = []
        self.perm = {s: self._perm(s) for s in STRATA}

    def _perm(self, s):
        rng = np.random.default_rng(seed64(s, self.epoch_index, self.state[s]["counter"], self.policy))
        return rng.permutation(len(self.idx[s]))

    def next_batch(self):
        out = []
        for s in STRATA:
            need = self.quota[s]
            while need:
                st = self.state[s]
                take = min(need, len(self.perm[s]) - st["pos"])
                out.append(self.idx[s][self.perm[s][st["pos"]:st["pos"] + take]])
                st["pos"] += take; need -= take
                if st["pos"] == len(self.perm[s]):
                    st["counter"] += 1; st["pos"] = 0
                    self.perm[s] = self._perm(s)
                    self.events.append({"stratum": s, "epoch_index": self.epoch_index, "reshuffle_counter": st["counter"],
                                        "seed64": seed64(s, self.epoch_index, st["counter"], self.policy)})
        return np.concatenate(out)


def evaluate(model, X, M, y, src, device, mask_mode):
    model.eval()
    parts = []
    with torch.no_grad():
        for s in range(0, len(y), 2048):
            xb = to_grid(torch.from_numpy(X[s:s+2048]).to(device))
            mb = to_grid(torch.from_numpy(M[s:s+2048]).to(device).float()) if mask_mode == "mask" else None
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                parts.append(model(xb, mask=mb).float())
        logits = torch.cat(parts)
        vloss = float(focal_loss_binary(logits, torch.from_numpy(y).to(device), gamma=GAMMA, alpha=None))
    model.train()
    if not math.isfinite(vloss):
        raise FloatingPointError("Non-finite validation loss.")
    pred = logits.argmax(1).cpu().numpy()
    out = {"val_loss": round(vloss, 6), **metrics(y, pred)}
    for name, code in (("nsl", 0), ("unsw", 1)):
        s = src == code
        out[name] = {"rows": int(s.sum()), **metrics(y[s], pred[s])}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--mask-mode", choices=["ones", "mask"], required=True, help="ones = B1 baseline, mask = B2 ablation")
    ap.add_argument("--sampler", choices=["equal25", "natural"], default="equal25")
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
    args = ap.parse_args()
    if args.batch % 4:
        raise ValueError("equal25 needs a batch size divisible by 4")

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 GPU required.")
    device = torch.device("cuda")
    run_dir = FRAMEWORK / "runs" / TASK / "M3" / f"train_{args.run_name}"
    ckpt = run_dir / "recovery_latest.pt"
    if args.resume:
        if not ckpt.is_file():
            raise FileNotFoundError(f"No recovery checkpoint for this run: {ckpt}")
    elif run_dir.exists():
        raise FileExistsError(f"Run folder exists; use --resume or a new --run-name: {run_dir}")

    print("Checking data identity (SHA-256)...", flush=True)
    th, vh = sha256(DATA / TRAIN[0]), sha256(DATA / VAL[0])
    if th != TRAIN[1] or vh != VAL[1]:
        raise RuntimeError("Train/validation SHA-256 mismatch with the Gate 2D manifest; refusing to train.")
    in_ch = 1 if args.mask_mode == "ones" else 2
    identity = {"experiment_id": "m3_bf16_v2", "task": TASK, "schema": CHECKPOINT_SCHEMA, "model": "M3",
                "dataset": "NSL-KDD+UNSW-NB15 (V2 12-feature schema)", "input_shape": [in_ch, 9, 9],
                "mask_mode": args.mask_mode, "variant": "B1" if args.mask_mode == "ones" else "B2",
                "sampler": args.sampler, "sampler_policy": "equal25" if args.sampler == "equal25" else "natural",
                "sampler_generator": "numpy.random.default_rng(seed64)" if args.sampler == "equal25" else "default_rng(SEED+epoch)",
                "model_source_sha256": sha256(IMPL / "ids_mtran_binary_gj.py"), "train_sha256": th, "val_sha256": vh,
                "precision": "bf16_autocast_fp32_params_fp32_loss", "optimizer": "Adam(fused)",
                "lr": args.lr, "betas": [0.99, 0.9999], "weight_decay": 0.0, "clip": args.clip,
                "batch": args.batch, "seed": SEED, "loss": "focal gamma=2 alpha=None",
                "lr_schedule": args.lr_schedule, "warmup_batches": args.warmup_batches,
                "min_lr_frac": args.min_lr_frac, "epochs": args.epochs,
                "selection": f"max full-val pooled macro-F1, ties -> lower val loss; per-source reported only; "
                             f"patience={args.patience}, min_delta={args.min_delta}"}

    Xt, Mt, yt, st_src = load_m3(DATA / TRAIN[0]); Xv, Mv, yv, sv = load_m3(DATA / VAL[0])
    strata_idx = {"nsl0": np.flatnonzero((st_src == 0) & (yt == 0)), "nsl1": np.flatnonzero((st_src == 0) & (yt == 1)),
                  "unsw0": np.flatnonzero((st_src == 1) & (yt == 0)), "unsw1": np.flatnonzero((st_src == 1) & (yt == 1))}
    mi = np.sort(np.random.RandomState(1042).choice(len(yv), min(50000, len(yv)), replace=False))
    Xm, Mm, ym, sm = Xv[mi], Mv[mi], yv[mi], sv[mi]
    n_batches = (len(yt) + args.batch - 1) // args.batch
    total_steps = args.epochs * n_batches

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    model = arch.IDSMTranBinary(side=9, in_channels=in_ch).to(device).float()
    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=args.lr, betas=(0.99, 0.9999), weight_decay=0.0, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda_factory(args.lr_schedule, total_steps, args.warmup_batches, args.min_lr_frac))

    st = {"epoch": 1, "next_batch": 0, "global_step": 0, "epoch_loss_sum": 0.0, "epoch_samples": 0,
          "best_macro_f1": -1.0, "best_val_loss": float("inf"), "best_epoch": 0, "patience_ref": -1.0,
          "bad_epochs": 0, "history": [], "monitor": [], "train_seconds": 0.0,
          "sampler_state": None, "sampler_events": []}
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
                     "strata_rows": {k: int(len(v)) for k, v in strata_idx.items()}}, run_dir / "run_identity.json")

    log_path = run_dir / "train_log.jsonl"

    def log(row):
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    sampler = None

    def save_recovery(reason):
        if sampler is not None:
            st["sampler_state"] = {s: dict(v) for s, v in sampler.state.items()}
        atomic_save({"identity": identity, "model": model.state_dict(), "optimizer": opt.state_dict(),
                     "scheduler": sched.state_dict(), "rng": capture_rng(), "state": st,
                     "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": reason}, ckpt, keep_prev=True)
        print(f"RECOVERY_SAVED reason={reason} epoch={st['epoch']} next_batch={st['next_batch']}", flush=True)

    def fmt_src(v):
        return " | ".join(f"{n.upper()} F1={v[n]['macro_f1']:.4f} P={v[n]['precision_malicious']:.4f} "
                          f"R={v[n]['recall_malicious']:.4f} FPR={v[n]['fpr']:.4f}" for n in ("nsl", "unsw"))

    print(f"RUN={run_dir}\nRECIPE model=M3 variant={identity['variant']} mask_mode={args.mask_mode} sampler={args.sampler} "
          f"batch={args.batch} lr={args.lr} clip={args.clip} schedule={args.lr_schedule} epochs={args.epochs} "
          f"batches/epoch={n_batches}\nSTRATA " + json.dumps({k: int(len(v)) for k, v in strata_idx.items()}), flush=True)
    model.train()
    done_this_call = 0
    last_save = time.time()
    loss_win = torch.zeros((), device=device); gmax = torch.zeros((), device=device)
    win_n = 0
    stop_reason = None
    try:
        while st["epoch"] <= args.epochs:
            ep = st["epoch"]
            if args.sampler == "equal25":
                sampler = QuotaSampler(strata_idx, args.batch, "equal25", ep - 1,
                                       state=st["sampler_state"] if st["next_batch"] else None)
                order = None
            else:
                sampler = None
                order = np.random.default_rng(SEED + ep).permutation(len(yt))
            print(f"EPOCH {ep} {'start' if st['next_batch'] == 0 else 'continuing at batch ' + str(st['next_batch'])}", flush=True)
            torch.cuda.synchronize(); seg = time.perf_counter()
            while st["next_batch"] < n_batches:
                b = st["next_batch"]
                ix = sampler.next_batch() if sampler else order[b*args.batch:(b+1)*args.batch]
                xb = to_grid(torch.from_numpy(Xt[ix]).to(device, non_blocking=True))
                mb = to_grid(torch.from_numpy(Mt[ix]).to(device, non_blocking=True).float()) if args.mask_mode == "mask" else None
                yb = torch.from_numpy(yt[ix]).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(xb, mask=mb)
                loss = focal_loss_binary(logits.float(), yb, gamma=GAMMA, alpha=None)
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(params, args.clip, foreach=True)
                if not bool((torch.isfinite(loss.detach()) & torch.isfinite(gnorm)).item()):
                    raise FloatingPointError(f"Non-finite loss/gradient at epoch {ep} batch {b}; "
                                             "last good recovery checkpoint is unchanged.")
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
                           "window_loss": round(wl, 6), "window_max_grad_norm": round(float(gmax), 4),
                           "lr": opt.param_groups[0]["lr"],
                           "samples_per_sec": round(st["global_step"] * args.batch / max(st["train_seconds"], 1e-9), 1)}
                    log(row); loss_win.zero_(); gmax.zero_()
                    print(f"E{ep} {st['next_batch']}/{n_batches} loss={wl:.5f} gmax={row['window_max_grad_norm']:.3f} "
                          f"lr={row['lr']:.2e} {row['samples_per_sec']:.0f}/s", flush=True)
                if args.monitor_every and st["next_batch"] % args.monitor_every == 0 and st["next_batch"] != n_batches:
                    m = {"type": "monitor", "epoch": ep, "batch": st["next_batch"],
                         **evaluate(model, Xm, Mm, ym, sm, device, args.mask_mode)}
                    st["monitor"].append(m); log(m)
                    print(f"  MONITOR pooled F1={m['macro_f1']:.4f} P={m['precision_malicious']:.4f} "
                          f"R={m['recall_malicious']:.4f} FPR={m['fpr']:.4f} || {fmt_src(m)}", flush=True)
                    torch.cuda.synchronize(); seg = time.perf_counter()
                if time.time() - last_save >= args.save_every_min * 60:
                    save_recovery("timer"); last_save = time.time()
                    torch.cuda.synchronize(); seg = time.perf_counter()
                if last_batch_of_call:
                    stop_reason = f"max_batches={args.max_batches}"
                    break
            if stop_reason:
                break

            v = evaluate(model, Xv, Mv, yv, sv, device, args.mask_mode)
            if sampler is not None:
                st["sampler_events"].extend(sampler.events)
            row = {"type": "epoch", "epoch": ep, "train_loss": round(st["epoch_loss_sum"] / max(st["epoch_samples"], 1), 6),
                   "train_seconds_total": round(st["train_seconds"], 1),
                   "reshuffles": ({s: sampler.state[s]["counter"] for s in STRATA} if sampler else None), **v}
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
            st.update(epoch=ep + 1, next_batch=0, epoch_loss_sum=0.0, epoch_samples=0, sampler_state=None)
            sampler = None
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
        "history": st["history"], "monitor": st["monitor"], "sampler_events": st["sampler_events"]}
    atomic_json(report, run_dir / f"report_{time.strftime('%Y%m%d_%H%M%S')}.json")
    print(f"STOP: {stop_reason}. Best epoch {st['best_epoch']} macroF1={st['best_macro_f1']:.5f}. RUN={run_dir}", flush=True)


if __name__ == "__main__":
    main()
