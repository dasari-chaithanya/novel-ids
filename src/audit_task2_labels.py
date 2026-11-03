"""
Task 2 (multiclass) read-only label audit. Train/validation partitions only; sealed tests are not read.

1. Recovers the raw attack label of every Gate 2D row from its row_id (NSL: KDDTrain+ line; UNSW: shard + line)
   and maps it to the authoritative V2 6-class taxonomy (V2_SOURCE_LABEL_MAPPING.md).
2. Verifies the recovered labels agree with the stored binary y (class 0 <=> y 0) on every row.
3. Reports per-model, per-partition class supports.
4. Measures label conflicts: identical model inputs X carrying different classes, and the resulting
   best-achievable (majority-vote) accuracy, per model, on the training partition.
Writes task2_label_audit.json next to this script's framework runs folder.
"""
import hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

DATA = Path(r"C:\IDS_task1_binary\phase2_gate2d_materialized_r2")
RAW = Path(r"D:\AI_projects\cyber\IDS\cross_dataset\data\raw")
OUT = Path(r"C:\IDS_task1_binary\ids_v2_framework\task2_label_audit.json")
CLASSES = ["Normal", "DoS/DDoS", "Recon", "Exploits", "Backdoors", "Generic/Fuzzers"]
NSL_MAP = {"normal": 0}
NSL_MAP.update({k: 1 for k in "neptune smurf pod teardrop land back apache2 udpstorm processtable mailbomb worm".split()})
NSL_MAP.update({k: 2 for k in "ipsweep nmap portsweep satan mscan saint".split()})
NSL_MAP.update({k: 3 for k in ("buffer_overflow ftp_write guess_passwd httptunnel imap loadmodule multihop named perl phf ps "
                               "rootkit sendmail snmpgetattack snmpguess spy sqlattack warezclient warezmaster xlock xsnoop xterm").split()})
UNSW_MAP = {"": 0, "normal": 0, "benign": 0, "dos": 1, "reconnaissance": 2, "analysis": 2, "exploits": 3, "shellcode": 3,
            "worms": 3, "backdoor": 4, "backdoors": 4, "generic": 5, "fuzzers": 5}


def load_raw_labels():
    lab = {}
    with open(RAW / "NSL-KDD" / "KDDTrain+.txt", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            lab[f"nsl_1_{i:07d}"] = NSL_MAP[line.rstrip("\r\n").split(",")[41].strip().lower()]
    for fid in (1, 2, 3, 4):
        with open(RAW / "UNSW-NB15" / f"UNSW-NB15_{fid}.csv", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f, 1):
                cat = line.rstrip("\r\n").rsplit(",", 2)[1].strip().lower()
                lab[f"unsw_{fid}_{i:07d}"] = UNSW_MAP[cat]
    return lab


def main():
    lab = load_raw_labels()
    rep = {"taxonomy": CLASSES, "sealed_tests_read": False, "models": {}}
    for model in ("m1", "m2", "m3"):
        rep["models"][model] = {}
        for part in ("train", "val"):
            with np.load(DATA / f"{model}_{part}.npz", allow_pickle=False) as z:
                X = np.ascontiguousarray(z["X"]).reshape(len(z["y"]), -1)
                y, rid, ds = z["y"], z["row_id"], z["ds"]
            c = np.array([lab[r.decode()] for r in rid], dtype=np.int64)
            agree = bool(np.all((c == 0) == (y == 0)))
            entry = {"rows": int(len(c)), "binary_agreement": agree}
            for src in np.unique(ds):
                s = ds == src
                entry[src.decode()] = {CLASSES[k]: int(v) for k, v in sorted(Counter(c[s].tolist()).items())}
            if part == "train":
                groups = defaultdict(Counter)
                for xi, ci in zip(X, c):
                    groups[hashlib.blake2b(xi.tobytes(), digest_size=16).digest()][int(ci)] += 1
                conf = [g for g in groups.values() if len(g) > 1]
                entry["unique_inputs"] = len(groups)
                entry["conflicting_input_groups"] = len(conf)
                entry["rows_in_conflicting_groups"] = int(sum(sum(g.values()) for g in conf))
                lost = sum(sum(g.values()) - max(g.values()) for g in conf)
                entry["majority_vote_ceiling_accuracy"] = round(1 - lost / len(c), 6)
                pair = Counter()
                for g in conf:
                    ks = sorted(g)
                    for a in range(len(ks)):
                        for b in range(a + 1, len(ks)):
                            pair[f"{CLASSES[ks[a]]} | {CLASSES[ks[b]]}"] += min(g[ks[a]], g[ks[b]])
                entry["top_conflict_pairs"] = dict(pair.most_common(6))
            rep["models"][model][part] = entry
            print(model, part, json.dumps(entry), flush=True)
    OUT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"REPORT={OUT}")


if __name__ == "__main__":
    main()
