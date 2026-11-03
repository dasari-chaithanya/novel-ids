"""Task 2 CPU tests (synthetic tensors + label sidecars; no training data inputs, no sealed tests)."""
import json, re, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ids_v2_train_mc as mc  # noqa: E402
from audit_task2_labels import NSL_MAP, UNSW_MAP, load_raw_labels  # noqa: E402

results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


# 1. Logit counts per model (forward on CPU, synthetic input).
torch.manual_seed(0)
for mid, x in (("M1", torch.rand(5, 1, 12, 12)), ("M2", torch.rand(5, 1, 15, 15)), ("M3", mc.to_grid(torch.rand(5, 12)))):
    out = mc.build_model(mid, "ones", mc.SPECS[mid]["n_classes"])(x, mask=None)
    check(f"1. {mid} logits shape", tuple(out.shape) == (5, mc.SPECS[mid]["n_classes"]), str(tuple(out.shape)))
b2 = mc.build_model("M3", "mask", 6)
check("1. M3-B2 logits shape (with mask)", tuple(b2(mc.to_grid(torch.rand(5, 12)), mask=mc.to_grid(torch.ones(5, 12))).shape) == (5, 6))

# 2. Class index mapping matches V2_SOURCE_LABEL_MAPPING.md, and sidecars match raw labels.
doc = Path(r"D:\AI_projects\cyber\IDS\V2_SOURCE_LABEL_MAPPING.md").read_text(encoding="utf-8")
ok = True
for line in doc.splitlines():
    m = re.match(r"\| (\d) [^|]+\| (.+) \|", line)
    if m and "no NSL support" not in m.group(2):
        for raw in re.findall(r"([a-z_0-9]+) \(", m.group(2)):
            got = NSL_MAP.get(raw, UNSW_MAP.get(raw))
            ok &= got == int(m.group(1))
check("2. every documented raw label maps to its documented class", ok)
check("2. class names in index order", mc.CLASSES == ["Normal", "DoS/DDoS", "Recon", "Exploits", "Backdoors", "Generic/Fuzzers"])
lab = load_raw_labels()
for model in ("m1", "m2", "m3"):
    with np.load(mc.DATA / f"{model}_val.npz", allow_pickle=False) as z:
        rid = z["row_id"]
    y6 = np.load(mc.LABELS / f"{model}_val_y6.npy")
    idx = np.random.RandomState(1).choice(len(rid), 2000, replace=False)
    check(f"2. {model} val sidecar matches raw labels (2,000 random rows)", all(lab[rid[i].decode()] == y6[i] for i in idx))
check("2. M1 sidecars contain only classes 0-3",
      np.load(mc.LABELS / "m1_train_y6.npy").max() <= 3 and np.load(mc.LABELS / "m1_val_y6.npy").max() <= 3)

# 3. Loss: target format and agreement with the closed form; gamma=0 reduces to cross-entropy.
lg = torch.randn(8, 6); t = torch.randint(0, 6, (8,))
ce = F.cross_entropy(lg, t, reduction="none"); manual = ((1 - torch.exp(-ce)) ** 2 * ce).mean()
check("3. focal loss equals closed form", torch.allclose(mc.focal_multiclass(lg, t), manual))
check("3. gamma=0 equals cross-entropy", torch.allclose(mc.focal_multiclass(lg, t, gamma=0.0), F.cross_entropy(lg, t)))
for bad, why in ((t.float(), "float targets"), (F.one_hot(t, 6), "one-hot targets"), (t[:4], "length mismatch")):
    try:
        mc.focal_multiclass(lg, bad); check(f"3. rejects {why}", False)
    except ValueError:
        check(f"3. rejects {why}", True)

# 4. Metrics with hand-computed answers.
y = np.array([0, 0, 0, 1, 1, 2, 2, 2, 3, 3]); p = np.array([0, 0, 1, 1, 1, 2, 2, 0, 3, 2])
m = mc.metrics_mc(y, p, 4)
exp_f1 = {"Normal": 2 * (2 / 3) * (2 / 3) / (4 / 3), "DoS/DDoS": 2 * (2 / 3) * 1 / (5 / 3), "Recon": 2 * (2 / 3) * (2 / 3) / (4 / 3), "Exploits": 2 * 1 * 0.5 / 1.5}
check("4. per-class F1 values", all(abs(m["per_class"][k]["f1"] - v) < 1e-5 for k, v in exp_f1.items()))
check("4. macro-F1 = unweighted mean", abs(m["macro_f1"] - np.mean(list(exp_f1.values()))) < 1e-5)
check("4. weighted-F1 = support-weighted mean", abs(m["weighted_f1"] - sum(exp_f1[k] * s for k, s in zip(exp_f1, (3, 2, 3, 2))) / 10) < 1e-5)
check("4. accuracy", m["accuracy"] == 0.7)
check("4. attack-vs-normal (any attack class counts as attack)", m["attack_vs_normal"]["tp"] == 6 and m["attack_vs_normal"]["fn"] == 1 and m["attack_vs_normal"]["fp"] == 1)

# 5. Unsupported classes are N/A, not zero, and excluded from macro averages.
m5 = mc.metrics_mc(np.array([0, 1, 2, 3]), np.array([0, 1, 2, 5]), 6)
check("5. classes without support are N/A", m5["per_class"]["Backdoors"]["f1"] is None and m5["per_class"]["Generic/Fuzzers"]["note"].startswith("N/A"))
check("5. macro-F1 averages supported classes only", m5["supported_classes"] == 4 and abs(m5["macro_f1"] - 0.75) < 1e-6)
check("5. predictions into an unsupported class still count as errors", m5["per_class"]["Generic/Fuzzers"]["predicted"] == 1 and m5["per_class"]["Exploits"]["recall"] == 0.0)

# 6. Confusion matrix layout.
cm = np.array(m["confusion_matrix"])
check("6. confusion matrix is n_classes x n_classes", cm.shape == (4, 4))
check("6. rows = true class, columns = predicted", cm[2, 0] == 1 and cm[3, 2] == 1 and cm.sum() == 10)

# 7. Selection uses validation macro-F1 only; the runner never touches sealed tests.
check("7. higher macro-F1 wins", mc.is_better(0.80, 0.5, 0.79, 0.1))
check("7. exact tie -> lower validation loss wins", mc.is_better(0.80, 0.09, 0.80, 0.10) and not mc.is_better(0.80, 0.11, 0.80, 0.10))
src = Path(mc.__file__).read_text(encoding="utf-8")
check("7. runner source references no *_test.npz", "_test.npz" not in src and "_test_" not in src)

passed = sum(r for _, r in results)
print(f"\n{passed}/{len(results)} checks passed")
Path(r"C:\IDS_task1_binary\ids_v2_framework\task2_cpu_tests.json").write_text(
    json.dumps({"passed": passed, "total": len(results), "checks": [{"name": n, "pass": r} for n, r in results]}, indent=2), encoding="utf-8")
sys.exit(0 if passed == len(results) else 1)
