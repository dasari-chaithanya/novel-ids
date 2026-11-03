"""
IDS-MTran v2, Task 1: ONE-TIME sealed-test evaluation of a finished run's best.pt (default argmax, no tuning).

Refuses to run if the test SHA-256 does not match the Gate 2D manifest value, if best.pt does not carry
the expected experiment identity, or if a sealed test report already exists for the run (run once only).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids_v2_train import DATA, FRAMEWORK, MODELS, TASK, arch, evaluate, load, sha256  # noqa: E402

TEST = {"M1": ("m1_test.npz", "9e7f9f59eb73175e12d14a3ebca23f7729e14527d42ff09f74c232e7d403b46b"),
        "M2": ("m2_test.npz", "80e4aef027b0989eab401a5b4f88e54f14e9da50168db1e14d295f1c31896711")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(TEST))
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()
    spec = MODELS[args.model]
    run_dir = FRAMEWORK / "runs" / TASK / args.model / f"train_{args.run_name}"
    out = run_dir / "sealed_test_report.json"
    if out.exists():
        raise FileExistsError(f"Sealed test already evaluated for this run: {out}")
    test_path = DATA / TEST[args.model][0]
    th = sha256(test_path)
    print(f"TEST FILE  {test_path}\nSHA-256    {th}\nMANIFEST   {TEST[args.model][1]}\nMATCH      {th == TEST[args.model][1]}", flush=True)
    if th != TEST[args.model][1]:
        raise RuntimeError("Test SHA-256 mismatch; refusing.")
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    if best["identity"]["experiment_id"] != f"{args.model.lower()}_bf16_v2" or best["identity"]["model"] != args.model:
        raise RuntimeError("best.pt identity mismatch; refusing.")

    device = torch.device("cuda")
    model = getattr(arch, spec["builder"])().to(device).float()
    model.load_state_dict(best["model"], strict=True)
    X, y = load(test_path, spec["shape"])
    m = evaluate(model, X, y, device)
    m["test_loss"] = m.pop("val_loss")
    m["balanced_accuracy"] = round((m["recall_malicious"] + m["recall_normal"]) / 2, 6)
    report = {"task": TASK, "model": args.model, "run": args.run_name, "phase": "sealed_test_one_time",
              "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"), "test_path": str(test_path), "test_sha256": th,
              "test_rows": int(len(y)), "test_class_counts": {"normal": int((y == 0).sum()), "malicious": int((y == 1).sum())},
              "checkpoint": {"file": str(run_dir / "best.pt"), "epoch": int(best["epoch"]),
                             "selected_by": "full-validation macro-F1", "validation_metrics": best["val"]},
              "decision_rule": "argmax (no threshold tuning)", "precision": "bf16_autocast eval",
              "identity": best["identity"], "test_metrics": m}
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"epoch": report["checkpoint"]["epoch"], "rows": report["test_rows"],
                      "class_counts": report["test_class_counts"], **m}, indent=2))
    print(f"REPORT={out}")


if __name__ == "__main__":
    main()
