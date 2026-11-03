"""
Copies each registered model's run artifacts into backend/models/<id>/ so the web app is self-contained:
best.pt, sealed_test_report.json, run_identity.json, and epochs.json (the per-epoch validation records
from train_log.jsonl). Also copies the Task 2 audit files into data/reports/.

  python tools/collect_runs.py          (re-run after retraining; checks SHA-256 against registry.json)
"""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REG = json.loads((ROOT / "models" / "registry.json").read_text(encoding="utf-8"))
FRAMEWORK = Path(r"C:\IDS_task1_binary\ids_v2_framework")
AUDITS = ["task2_conflict_ceiling_audit.json", "task2_label_audit.json", "task2_cpu_tests.json",
          "task2_labels/task2_labels_manifest.json"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


for e in REG["models"]:
    src, dst = Path(e["run_dir"]), ROOT / "models" / e["id"]
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("best.pt", "sealed_test_report.json", "run_identity.json"):
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    got = sha256(dst / "best.pt")
    if got != e["sha256"]:
        raise SystemExit(f"{e['id']}: best.pt sha256 {got} != registry {e['sha256']}")
    epochs = [r for r in map(json.loads, (src / "train_log.jsonl").read_text(encoding="utf-8").splitlines())
              if r.get("type") == "epoch"]
    (dst / "epochs.json").write_text(json.dumps(epochs), encoding="utf-8")
    print(f"{e['id']}: {len(epochs)} epochs, sha256 ok")

rep = ROOT / "data" / "reports"
rep.mkdir(parents=True, exist_ok=True)
for a in AUDITS:
    shutil.copy2(FRAMEWORK / a, rep / Path(a).name)
print("audits copied to", rep)
