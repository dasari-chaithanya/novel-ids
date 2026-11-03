"""
Task 2: write multiclass label sidecars for the Gate 2D train/validation partitions (sealed tests are labelled
only inside the one-time test evaluation).

For each model/partition: task2_labels/{model}_{part}_y6.npy (int64, V2 6-class index, same row order as the
Gate 2D npz). The manifest records the sidecar SHA-256, the source npz SHA-256, the SHA-256 of the row_id array
it was derived from, class counts, and the binary-agreement check. Refuses to overwrite existing sidecars.
"""
import hashlib, json, sys
from collections import Counter
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_task2_labels import CLASSES, DATA, load_raw_labels  # noqa: E402

OUT = Path(r"C:\IDS_task1_binary\ids_v2_framework\task2_labels")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    lab = load_raw_labels()
    manifest = {"taxonomy": CLASSES, "mapping_source": r"D:\AI_projects\cyber\IDS\V2_SOURCE_LABEL_MAPPING.md",
                "raw_sources": [r"...\NSL-KDD\KDDTrain+.txt (label col 41)", r"...\UNSW-NB15\UNSW-NB15_{1..4}.csv (attack_cat col 47)"],
                "files": {}}
    for model in ("m1", "m2", "m3"):
        for part in ("train", "val"):
            src = DATA / f"{model}_{part}.npz"
            dst = OUT / f"{model}_{part}_y6.npy"
            if dst.exists():
                raise FileExistsError(dst)
            with np.load(src, allow_pickle=False) as z:
                rid, y = z["row_id"], z["y"]
            y6 = np.array([lab[r.decode()] for r in rid], dtype=np.int64)
            if not np.all((y6 == 0) == (y == 0)):
                raise RuntimeError(f"{model}_{part}: multiclass labels disagree with binary y")
            np.save(dst, y6)
            manifest["files"][dst.name] = {"sha256": sha(dst), "source_npz": src.name, "source_npz_sha256": sha(src),
                                           "row_id_sha256": hashlib.sha256(rid.tobytes()).hexdigest(), "rows": int(len(y6)),
                                           "binary_agreement": True,
                                           "class_counts": {CLASSES[k]: int(v) for k, v in sorted(Counter(y6.tolist()).items())}}
            print(dst.name, manifest["files"][dst.name]["class_counts"], flush=True)
    (OUT / "task2_labels_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("MANIFEST", OUT / "task2_labels_manifest.json")


if __name__ == "__main__":
    main()
