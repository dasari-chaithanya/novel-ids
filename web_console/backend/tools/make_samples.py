"""
Builds the downloadable / one-click sample files in data/samples/ from VALIDATION rows only
(the sealed test partitions are never used). Rows are written exactly as they appear in the raw
dataset files (no header), so they exercise the same parser a user upload does.

  python tools/make_samples.py
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.gate2d import Gate2D  # noqa: E402
from app.config import PARAMS_PATH, SAMPLES_DIR  # noqa: E402
from tools.parity_check import raw_lines, GATE2D  # noqa: E402

rng = np.random.default_rng(42)
pre = Gate2D(PARAMS_PATH)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
files = []


def write(name, lines, title, desc):
    (SAMPLES_DIR / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    _, _, labels, _, _ = pre.read("\n".join(lines))
    counts = {c: int(sum(1 for v in labels if v == i)) for i, c in enumerate(pre.classes)}
    files.append({"name": name, "title": title, "description": desc, "rows": len(lines),
                  "class_counts": {k: v for k, v in counts.items() if v}})
    print(name, len(lines), counts)


for part, src, per_class, natural in (("m1", "nsl", 120, 2000), ("m2", "unsw", 150, 5000)):
    with np.load(GATE2D / f"{part}_val.npz", allow_pickle=False) as z:
        rid = z["row_id"]
    lines = raw_lines(rid)
    text = [lines[r.decode()] for r in rid]
    _, _, labels, _, _ = pre.read("\n".join(text))
    lab = np.array(labels)
    pick = []
    for c in range(6):
        idx = np.nonzero(lab == c)[0]
        if len(idx):
            pick += rng.choice(idx, min(per_class, len(idx)), replace=False).tolist()
    pick = sorted(pick)
    nice = "NSL-KDD" if src == "nsl" else "UNSW-NB15"
    write(f"{src}_validation_sample.csv", [text[i] for i in pick], f"{nice} · balanced validation sample",
          f"Up to {per_class} validation rows per attack family, raw {nice} format, labels included.")
    nat = sorted(rng.choice(len(text), natural, replace=False).tolist())
    write(f"{src}_validation_natural.csv", [text[i] for i in nat], f"{nice} · natural-mix validation sample",
          f"{natural:,} random validation rows at the dataset's real class mix, raw {nice} format, labels included.")

(SAMPLES_DIR / "samples.json").write_text(json.dumps({"files": files}, indent=1), encoding="utf-8")
