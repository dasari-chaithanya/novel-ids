"""
Exports the train-fitted Gate 2D preprocessing parameters into backend/models/gate2d_params.json.

The web app never touches the training data at run time; everything it needs to turn a raw
NSL-KDD or UNSW-NB15 row into the exact M1 / M2 / M3 model input comes from this file.

  python tools/export_gate2d_params.py

Sources (read-only):
  manifest.json  - fitted vocabularies and numeric scalers (manifest["fitting"])
  m2_val.npz     - the transformed value the materializer writes into a missing UNSW cell
                   (median imputation; the median itself is not stored in the manifest)
"""
import hashlib
import json
from pathlib import Path
import numpy as np

GATE2D = Path(r"C:\IDS_task1_binary\phase2_gate2d_materialized_r2")
OUT = Path(__file__).resolve().parent.parent / "models" / "gate2d_params.json"

CLASSES = ["Normal", "DoS/DDoS", "Recon", "Exploits", "Backdoors", "Generic/Fuzzers"]
NSL_MAP = {"normal": 0}
NSL_MAP.update({k: 1 for k in "neptune smurf pod teardrop land back apache2 udpstorm processtable mailbomb worm".split()})
NSL_MAP.update({k: 2 for k in "ipsweep nmap portsweep satan mscan saint".split()})
NSL_MAP.update({k: 3 for k in ("buffer_overflow ftp_write guess_passwd httptunnel imap loadmodule multihop named perl phf ps "
                               "rootkit sendmail snmpgetattack snmpguess spy sqlattack warezclient warezmaster xlock xsnoop xterm").split()})
UNSW_MAP = {"": 0, "normal": 0, "benign": 0, "dos": 1, "reconnaissance": 2, "analysis": 2, "exploits": 3, "shellcode": 3,
            "worms": 3, "backdoor": 4, "backdoors": 4, "generic": 5, "fuzzers": 5}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    man_path = GATE2D / "manifest.json"
    fit = json.loads(man_path.read_text(encoding="utf-8"))["fitting"]
    m2 = fit["m2"]
    off_n, off_i = m2["offsets"]["numeric"], m2["offsets"]["indicators"]
    # numeric columns 30/31/32 (raw cols 37/38/39) are median-imputed when their indicator is 1
    with np.load(GATE2D / "m2_val.npz", allow_pickle=False) as z:
        X = z["X"].reshape(len(z["y"]), -1)
    missing = {}
    for k, j in enumerate((30, 31, 32)):
        rows = X[:, off_i + k] == 1.0
        vals = np.unique(X[rows, off_n + j])
        if rows.sum() == 0 or len(vals) != 1:
            raise SystemExit(f"indicator {k}: expected one imputed value, found {vals[:5]} over {rows.sum()} rows")
        missing[str(j)] = float(vals[0])
    out = {
        "source": {"manifest": str(man_path), "manifest_sha256": sha256(man_path),
                   "m2_val_sha256": sha256(GATE2D / "m2_val.npz"),
                   "note": "Gate 2D r2 train-fitted parameters; sealed test files are not read."},
        "classes": CLASSES, "nsl_label_map": NSL_MAP, "unsw_label_map": UNSW_MAP,
        "m1": fit["m1"], "m2": {**m2, "missing_transformed": missing}, "m3": fit["m3"],
    }
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {OUT}  (M2 imputed cells: {missing})")


if __name__ == "__main__":
    main()
