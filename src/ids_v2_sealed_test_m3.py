"""
IDS-MTran v2, Task 1: ONE-TIME sealed-test evaluation of an M3 run's best.pt (default argmax, no tuning),
with the mandatory per-source breakdown (spec §E.4/E.6).

Refuses to run if the test SHA-256 does not match the Gate 2D manifest, if best.pt is not an M3 v2 checkpoint,
or if a sealed test report already exists for the run. Also checks that the M3 test rows are exactly the
M1 + M2 test rows (row_id arrays only), so per-source results are comparable with the specialists.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids_v2_train import DATA, FRAMEWORK, TASK, arch, sha256  # noqa: E402
from ids_v2_train_m3 import evaluate, load_m3  # noqa: E402

TEST = ("m3_test.npz", "e35d99dd649bd7c40ac5194b93bc277ad1dd89cd922380055a45eabe48badb28")
SPECIALIST_TEST = {"nsl": ("m1_test.npz", "9e7f9f59eb73175e12d14a3ebca23f7729e14527d42ff09f74c232e7d403b46b"),
                   "unsw": ("m2_test.npz", "80e4aef027b0989eab401a5b4f88e54f14e9da50168db1e14d295f1c31896711")}


def row_ids(path):
    with np.load(path, allow_pickle=False) as z:
        return np.asarray(z["row_id"]), np.asarray(z["ds"]) if "ds" in z.files else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()
    run_dir = FRAMEWORK / "runs" / TASK / "M3" / f"train_{args.run_name}"
    out = run_dir / "sealed_test_report.json"
    if out.exists():
        raise FileExistsError(f"Sealed test already evaluated for this run: {out}")
    test_path = DATA / TEST[0]
    th = sha256(test_path)
    print(f"TEST FILE  {test_path}\nSHA-256    {th}\nMANIFEST   {TEST[1]}\nMATCH      {th == TEST[1]}", flush=True)
    if th != TEST[1]:
        raise RuntimeError("Test SHA-256 mismatch; refusing.")
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    ident = best["identity"]
    if ident["experiment_id"] != "m3_bf16_v2" or ident["model"] != "M3":
        raise RuntimeError("best.pt identity mismatch; refusing.")

    rid, ds = row_ids(test_path)
    same_rows = {}
    for src, (name, sha) in SPECIALIST_TEST.items():
        if sha256(DATA / name) != sha:
            raise RuntimeError(f"{name} SHA mismatch")
        spec_ids, _ = row_ids(DATA / name)
        same_rows[src] = bool(np.array_equal(np.sort(rid[ds == src.encode()]), np.sort(spec_ids)))
    print(f"M3 test rows identical to specialist test rows: {same_rows}", flush=True)

    device = torch.device("cuda")
    in_ch = 1 if ident["mask_mode"] == "ones" else 2
    model = arch.IDSMTranBinary(side=9, in_channels=in_ch).to(device).float()
    model.load_state_dict(best["model"], strict=True)
    X, M, y, src = load_m3(test_path)
    m = evaluate(model, X, M, y, src, device, ident["mask_mode"])
    m["test_loss"] = m.pop("val_loss")
    for scope in (m, m["nsl"], m["unsw"]):
        scope["balanced_accuracy"] = round((scope["recall_malicious"] + scope["recall_normal"]) / 2, 6)
    report = {"task": TASK, "model": "M3", "variant": ident["variant"], "mask_mode": ident["mask_mode"],
              "run": args.run_name, "phase": "sealed_test_one_time", "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"),
              "test_path": str(test_path), "test_sha256": th, "test_rows": int(len(y)),
              "test_rows_by_source": {"nsl": int((src == 0).sum()), "unsw": int((src == 1).sum())},
              "test_rows_identical_to_specialist_tests": same_rows,
              "checkpoint": {"file": str(run_dir / "best.pt"), "epoch": int(best["epoch"]),
                             "selected_by": "full-validation pooled macro-F1", "validation_metrics": best["val"]},
              "decision_rule": "argmax (no threshold tuning)", "precision": "bf16_autocast eval",
              "identity": ident, "test_metrics": m}
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"variant": ident["variant"], "epoch": int(best["epoch"]), **{k: v for k, v in m.items()}}, indent=2))
    print(f"REPORT={out}")


if __name__ == "__main__":
    main()
