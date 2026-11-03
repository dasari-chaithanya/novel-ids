"""
IDS-MTran v2, Task 2: ONE-TIME sealed-test evaluation of a multiclass run's best.pt (argmax, no tuning).

Test multiclass labels are recovered here (and only here) from the test row_ids and the raw files, with the same
V2 mapping as the sidecars, and must agree with the stored binary y on every row. Refuses on a test SHA mismatch,
an identity mismatch, or if a sealed test report already exists for the run. M3 reports per-source results.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids_v2_train import DATA, FRAMEWORK, sha256  # noqa: E402
from ids_v2_train_m3 import load_m3  # noqa: E402
import ids_v2_train_mc as mc  # noqa: E402
from audit_task2_labels import load_raw_labels  # noqa: E402

TEST = {"M1": ("m1_test.npz", "9e7f9f59eb73175e12d14a3ebca23f7729e14527d42ff09f74c232e7d403b46b"),
        "M2": ("m2_test.npz", "80e4aef027b0989eab401a5b4f88e54f14e9da50168db1e14d295f1c31896711"),
        "M3": ("m3_test.npz", "e35d99dd649bd7c40ac5194b93bc277ad1dd89cd922380055a45eabe48badb28")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(TEST))
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()
    mid = args.model
    run_dir = FRAMEWORK / "runs" / mc.TASK / mid / f"train_{args.run_name}"
    out = run_dir / "sealed_test_report.json"
    if out.exists():
        raise FileExistsError(f"Sealed test already evaluated for this run: {out}")
    path = DATA / TEST[mid][0]
    th = sha256(path)
    print(f"TEST FILE  {path}\nSHA-256    {th}\nMANIFEST   {TEST[mid][1]}\nMATCH      {th == TEST[mid][1]}", flush=True)
    if th != TEST[mid][1]:
        raise RuntimeError("Test SHA-256 mismatch; refusing.")
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    ident = best["identity"]
    if ident["task"] != mc.TASK or ident["model"] != mid:
        raise RuntimeError("best.pt identity mismatch; refusing.")
    ncls = ident["n_classes"]

    with np.load(path, allow_pickle=False) as z:
        rid = z["row_id"]
    if mid == "M3":
        X, M, ybin, src = load_m3(path)
    else:
        with np.load(path, allow_pickle=False) as z:
            X = np.ascontiguousarray(z["X"], dtype=np.float32); ybin = np.asarray(z["y"], dtype=np.int64)
        M, src = None, np.full(len(ybin), 0 if mid == "M1" else 1, dtype=np.int8)
    lab = load_raw_labels()
    y = np.array([lab[r.decode()] for r in rid], dtype=np.int64)
    if not np.all((y == 0) == (ybin == 0)):
        raise RuntimeError("Recovered test labels disagree with binary y; refusing.")
    if y.max() >= ncls:
        raise RuntimeError("Test label outside the model's class head; refusing.")

    device = torch.device("cuda")
    model = mc.build_model(mid, ident["mask_mode"] or "ones", ncls).to(device).float()
    model.load_state_dict(best["model"], strict=True)
    m = mc.evaluate(mid, model, X, M, y, src, device, ncls, ident["mask_mode"] or "ones")
    m["test_loss"] = m.pop("val_loss")
    report = {"task": mc.TASK, "model": mid, "variant": ident["variant"], "run": args.run_name, "phase": "sealed_test_one_time",
              "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"), "test_path": str(path), "test_sha256": th,
              "test_rows": int(len(y)), "test_labels": "recovered from row_id + raw files at evaluation time (V2 mapping)",
              "checkpoint": {"file": str(run_dir / "best.pt"), "epoch": int(best["epoch"]),
                             "selected_by": "full-validation macro-F1 over supported classes", "validation_metrics": best["val"]},
              "decision_rule": "argmax (no threshold tuning)", "identity": ident, "test_metrics": m}
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"epoch": int(best["epoch"]), "rows": int(len(y)), **m}, indent=1))
    print(f"REPORT={out}")


if __name__ == "__main__":
    main()
