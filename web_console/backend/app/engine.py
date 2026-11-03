from __future__ import annotations
import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path
import numpy as np
import torch

from .config import REGISTRY_PATH, MODELS_DIR, MODEL_SRC_DIR, PARAMS_PATH, INFER_BATCH
from .gate2d import Gate2D

ARCH_FILE = MODEL_SRC_DIR / "ids_mtran_binary_gj.py"
ARCH_SHA = "b93039ea51e98324d27ed0b424cb839283e853eea662f0f2189d37d10a4a256a"
SIDE = {"M1": 12, "M2": 15, "M3": 9}
DEVICE = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("IDS_DEVICE", "auto") != "cpu" else "cpu")
# Training evaluated with BF16 autocast on CUDA in batches of 1024; on a GPU the console does the same so its
# predictions match the recorded results. On CPU it runs FP32 (a handful of borderline rows can differ).
BF16 = DEVICE.type == "cuda" and os.environ.get("IDS_PRECISION", "bf16") == "bf16"
PRECISION = "bf16-autocast" if BF16 else "fp32"
if DEVICE.type == "cpu":
    torch.set_num_threads(max(1, os.cpu_count() or 2))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _import_arch():
    got = sha256(ARCH_FILE)
    if got != ARCH_SHA:
        raise RuntimeError(f"{ARCH_FILE.name} sha256 {got} does not match the training source {ARCH_SHA}")
    spec = importlib.util.spec_from_file_location("ids_mtran_binary_gj", ARCH_FILE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ids_mtran_binary_gj"] = mod
    spec.loader.exec_module(mod)
    return mod


def _json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def to_grid(X: np.ndarray, side: int) -> np.ndarray:
    """(N, k) -> (N, 1, side, side), zero padded at the end (training: F.pad(...).view(-1,1,s,s))."""
    n = len(X)
    g = np.zeros((n, side * side), np.float32)
    g[:, :X.shape[1]] = X
    return g.reshape(n, 1, side, side)


class Model:
    def __init__(self, entry: dict, arch):
        self.entry = entry
        self.id, self.task, self.input = entry["id"], entry["task"], entry["input"]
        self.classes = entry["classes"]
        d = MODELS_DIR / self.id
        ck = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
        self.identity, self.epoch, self.val = ck.get("identity", {}), ck.get("epoch"), ck.get("val")
        self.net = arch.IDSMTranBinary(side=SIDE[self.input], in_channels=entry["in_channels"], n_classes=len(self.classes))
        self.net.load_state_dict(ck["model"], strict=True)
        self.net.to(DEVICE).eval()
        self.sha = sha256(d / "best.pt")
        self.sha_ok = self.sha == entry["sha256"]
        self.sealed = _json(d / "sealed_test_report.json")
        self.epochs = _json(d / "epochs.json") or []
        self.params = sum(p.numel() for p in self.net.parameters())

    def applies(self, src: str) -> bool:
        return self.entry["source"] in (src, "both")

    def grids(self, inputs: dict):
        if self.input == "M3":
            x = to_grid(inputs["M3"], 9)
            m = to_grid(inputs["M3_mask"].astype(np.float32), 9) if self.entry["in_channels"] == 2 else None
            return x, m
        return inputs[self.input].reshape(-1, 1, SIDE[self.input], SIDE[self.input]), None

    @torch.no_grad()
    def logits_from_grids(self, x: np.ndarray, m: np.ndarray | None) -> np.ndarray:
        out = []
        bs = 1024 if BF16 else INFER_BATCH
        for i in range(0, len(x), bs):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(DEVICE)
            mb = None if m is None else torch.from_numpy(np.ascontiguousarray(m[i:i + bs])).to(DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=BF16):
                out.append(self.net(xb, mb).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes)), np.float32)

    def logits(self, inputs: dict) -> np.ndarray:
        return self.logits_from_grids(*self.grids(inputs))

    def summary(self):
        return {"id": self.id, "task": self.task, "input": self.input, "name": self.entry["name"],
                "source": self.entry["source"], "role": self.entry["role"], "variant": self.entry["variant"],
                "classes": self.classes, "epoch": self.epoch, "params": self.params,
                "sha256": self.sha, "sha_ok": self.sha_ok, "identity": self.identity, "val": self.val,
                "sealed": self.sealed, "epochs": self.epochs}


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.pre = Gate2D(PARAMS_PATH)
        self.registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        self.models: dict[str, Model] = {}
        self.errors: dict[str, str] = {}
        try:
            arch = _import_arch()
        except Exception as ex:
            arch, self.errors["architecture"] = None, f"{type(ex).__name__}: {ex}"
        for e in self.registry["models"]:
            if arch is None:
                self.errors[e["id"]] = "architecture source not loaded"
                continue
            try:
                self.models[e["id"]] = Model(e, arch)
            except Exception as ex:  # keep the server up and report why a model is unavailable
                self.errors[e["id"]] = f"{type(ex).__name__}: {ex}"

    def for_source(self, src: str, include_ablation=True):
        return [m for m in self.models.values() if m.applies(src) and (include_ablation or m.entry["role"] != "ablation")]

    def run(self, text: str):
        """Parse + transform + run every model that applies to this dataset. Returns a dict of arrays."""
        src, tokens, labels, line_no, notes = self.pre.read(text)
        inputs, raw12, ok, row_notes = self.pre.transform(src, tokens)
        t0 = time.perf_counter()
        out = {}
        with self.lock:
            for m in self.for_source(src):
                z = m.logits({k: v[ok] for k, v in inputs.items()})
                out[m.id] = softmax(z)
        dt = time.perf_counter() - t0
        keep = np.nonzero(ok)[0]
        return {"source": src, "tokens": [tokens[i] for i in keep], "labels": [labels[i] for i in keep],
                "line_no": [line_no[i] for i in keep], "raw12": raw12[ok],
                "inputs": {k: v[ok] for k, v in inputs.items()}, "probs": out, "seconds": dt,
                "notes": notes, "row_notes": row_notes, "n_input": len(tokens), "n_ok": int(ok.sum())}

    @torch.no_grad()
    def explain(self, m: Model, inputs: dict, top: int = 10):
        """Occlusion sensitivity for one row: zero each feature group and measure the change in the
        log-odds of the predicted class (Task 2) or of 'Attack' (Task 1)."""
        x, mk = m.grids(inputs)
        flat = x.reshape(1, -1)
        groups = self.pre.groups[m.input]
        rows = [flat[0].copy()]
        for _, cells in groups:
            r = flat[0].copy()
            r[cells] = 0.0
            rows.append(r)
        X = np.stack(rows).reshape(len(rows), *x.shape[1:])
        M = None if mk is None else np.repeat(mk, len(rows), 0)
        with self.lock:
            p = softmax(m.logits_from_grids(X, M))
        k = 1 if m.task == 1 else int(p[0].argmax())
        q = np.clip(p[:, k], 1e-7, 1 - 1e-7)
        lo = np.log(q / (1 - q))
        items = [{"feature": n, "delta": float(lo[0] - lo[i + 1]), "value_scaled": float(flat[0][c[0]])}
                 for i, (n, c) in enumerate(groups)]
        items.sort(key=lambda r: -abs(r["delta"]))
        return {"target": m.classes[k], "items": items[:top]}
