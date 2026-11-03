#!/usr/bin/env python
"""IDSMTranBinary — dedicated binary IDS architecture (Gate 3D implementation).

Implements the owner-provided research description for the Task 1 binary
cross-dataset IDS:

- P1: 1x1 convolution (fine-grained branch).
- P2: 3x3 dilated convolution (dilation 2).
- P3: two parallel 3x3 dilated convolutions (dilation 2) + 1x1 projection.
- PwP: average pooling + upsampling residual detail fusion.
- Top-down detail fusion from P1 into P2/P3.
- Three independent encoder-only Transformer branches (2 layers each) with
  FIXED sinusoidal positional encodings (0 trainable params).
- CFE: cross-scale concatenation + linear distillation.
- Binary classification head: (B, d_model) -> (B, 2) logits, Normal=0,
  Malicious=1.

Input contracts:
- M1: (B, 1, 12, 12) float32 -> (B, 2)
- M2: (B, 1, 15, 15) float32 -> (B, 2)
- M3: (B, 1, 9, 9) feature grid + (B, 1, 9, 9) mask grid -> (B, 2)

This file is self-contained: it imports only torch and the standard library.
It does NOT load datasets, checkpoints, or launch any training runner.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Fixed sinusoidal positional encoding (registered as a buffer: 0 trainable
# params, not learned, matches the research description).
# ---------------------------------------------------------------------------
def sinusoidal_positional_embedding(num_tokens: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(num_tokens, d_model)
    position = torch.arange(0, num_tokens, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)  # (1, num_tokens, d_model)


# ---------------------------------------------------------------------------
# Patching with Pooling (PwP): avg-pool + upsample residual detail fusion.
# ---------------------------------------------------------------------------
class PwP(nn.Module):
    def __init__(self, side: int):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size=2, stride=1)
        self.up = nn.Upsample(size=(side, side), mode="nearest")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, side, side) -> pool to (side-1, side-1) -> upsample ->
        # residual add. 0 trainable parameters.
        return x + self.up(self.pool(x))


# ---------------------------------------------------------------------------
# Multi-scale CNN: P1 / P2 / P3 branches.
# ---------------------------------------------------------------------------
class MultiScaleCNN(nn.Module):
    def __init__(self, in_channels: int, channels: int, side: int):
        super().__init__()
        self.in_channels = int(in_channels)
        self.channels = int(channels)
        self.side = int(side)

        # P1: fine-grained 1x1 convolution.
        self.p1 = nn.Sequential(
            nn.Conv2d(self.in_channels, self.channels, kernel_size=1),
            nn.BatchNorm2d(self.channels),
            nn.ReLU(inplace=True),
        )
        # P2: intermediate 3x3 dilated convolution (dilation 2).
        self.p2 = nn.Sequential(
            nn.Conv2d(
                self.in_channels,
                self.channels,
                kernel_size=3,
                padding=2,
                dilation=2,
            ),
            nn.BatchNorm2d(self.channels),
            nn.ReLU(inplace=True),
        )
        # P3: two parallel 3x3 dilated convolutions (dilation 2) fused by 1x1.
        self.p3a = nn.Sequential(
            nn.Conv2d(
                self.in_channels,
                self.channels,
                kernel_size=3,
                padding=2,
                dilation=2,
            ),
            nn.BatchNorm2d(self.channels),
            nn.ReLU(inplace=True),
        )
        self.p3b = nn.Sequential(
            nn.Conv2d(
                self.in_channels,
                self.channels,
                kernel_size=3,
                padding=3,
                dilation=3,
            ),
            nn.BatchNorm2d(self.channels),
            nn.ReLU(inplace=True),
        )
        self.p3proj = nn.Conv2d(2 * self.channels, self.channels, kernel_size=1)

        self.pwp_p1 = PwP(self.side)
        self.pwp_p2 = PwP(self.side)
        self.pwp_p3 = PwP(self.side)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.pwp_p1(self.p1(x))
        f2 = self.pwp_p2(self.p2(x))
        f3 = self.pwp_p3(self.p3proj(torch.cat([self.p3a(x), self.p3b(x)], dim=1)))
        # Top-down detail fusion from fine-grained P1 into P2/P3.
        f2 = f2 + f1
        f3 = f3 + f1
        return f1, f2, f3


# ---------------------------------------------------------------------------
# Cross Feature Enrichment (CFE): concatenate + linear distillation + residual.
# ---------------------------------------------------------------------------
class CFE(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.fuse = nn.Linear(3 * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.act = nn.ReLU(inplace=True)

    def forward(
        self, t1: torch.Tensor, t2: torch.Tensor, t3: torch.Tensor
    ) -> torch.Tensor:
        # tokens: (B, num_tokens, d_model) each.
        fused = self.act(self.norm(self.fuse(torch.cat([t1, t2, t3], dim=-1))))
        return fused + (t1 + t2 + t3) / 3.0


# ---------------------------------------------------------------------------
# IDSMTranBinary.
# ---------------------------------------------------------------------------
class IDSMTranBinary(nn.Module):
    """Binary IDS-MTran.

    Constructor args select the input contract:
      M1: side=12,  in_channels=1
      M2: side=15,  in_channels=1
      M3: side=9,   in_channels=2 (feature grid + mask grid)

    Forward returns (B, 2) logits: index 0 = Normal, index 1 = Malicious.
    """

    def __init__(
        self,
        side: int = 12,
        in_channels: int = 1,
        cnn_channels: int = 32,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        ff_dim: int = 256,
        dropout: float = 0.20,
        n_classes: int = 2,
    ):
        super().__init__()
        self.side = int(side)
        self.in_channels = int(in_channels)
        self.cnn_channels = int(cnn_channels)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.ff_dim = int(ff_dim)
        self.dropout = float(dropout)
        self.n_classes = int(n_classes)
        self.num_tokens = self.side * self.side

        self.cnn = MultiScaleCNN(self.in_channels, self.cnn_channels, self.side)

        self.proj = nn.Linear(self.cnn_channels, self.d_model)

        # FIXED sinusoidal positional encoding (buffer: 0 trainable params).
        self.register_buffer(
            "pos_enc",
            sinusoidal_positional_embedding(self.num_tokens, self.d_model),
            persistent=False,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.ff_dim,
            dropout=self.dropout,
            batch_first=True,
            activation="relu",
        )
        self.branches = nn.ModuleList(
            [nn.TransformerEncoder(encoder_layer, num_layers=self.n_layers)
             for _ in range(3)]
        )

        self.cfe = CFE(self.d_model)
        self.head = nn.Linear(self.d_model, self.n_classes)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # x: (B, C, side, side). For M3, mask: (B, 1, side, side) is concatenated
        # as the second channel so in_channels must be 2. For M1/M2, mask is None.
        if mask is not None:
            if self.in_channels != 2:
                raise ValueError(
                    "mask provided but model in_channels=%d != 2" % self.in_channels
                )
            if mask.shape != x.shape:
                raise ValueError(
                    "mask shape %s != x shape %s" % (tuple(mask.shape), tuple(x.shape))
                )
            x = torch.cat([x, mask], dim=1)

        expected = (x.shape[0], self.in_channels, self.side, self.side)
        if tuple(x.shape) != expected:
            raise ValueError(
                "expected input shape %s, got %s" % (expected, tuple(x.shape))
            )

        f1, f2, f3 = self.cnn(x)

        toks = []
        for f, branch in zip((f1, f2, f3), self.branches):
            t = self.proj(f.flatten(2).transpose(1, 2)) + self.pos_enc
            toks.append(branch(t))

        fused = self.cfe(toks[0], toks[1], toks[2])
        return self.head(fused.mean(dim=1))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# M3 adapter: stored (N, 12) features + (N, 12) mask -> (N, 1, 9, 9) grids.
# ---------------------------------------------------------------------------
class M3Adapter:
    """Map the frozen M3 stored representation to the model input grids.

    The 12 stored features are placed row-major into cells 0..11 of a 9x9 grid;
    remaining cells are zero pad. The availability mask is placed identically.
    Unavailable cells (mask=0) must NOT be interpreted as observed zeros.
    """

    def __init__(self, side: int = 9, n_features: int = 12):
        self.side = int(side)
        self.n_features = int(n_features)
        if self.n_features > self.side * self.side:
            raise ValueError(
                "n_features %d exceeds grid cells %d"
                % (self.n_features, self.side * self.side)
            )

    def adapt(self, X: torch.Tensor, M: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # X: (N, 12) float32, M: (N, 12) uint8 or float32.
        if X.dim() != 2 or X.shape[1] != self.n_features:
            raise ValueError("X must be (N, %d), got %s" % (self.n_features, tuple(X.shape)))
        if M.dim() != 2 or M.shape[1] != self.n_features:
            raise ValueError("M must be (N, %d), got %s" % (self.n_features, tuple(M.shape)))
        if X.shape[0] != M.shape[0]:
            raise ValueError("X and M must have the same N")

        n = X.shape[0]
        Xg = torch.zeros(n, 1, self.side, self.side, dtype=X.dtype, device=X.device)
        Mg = torch.zeros(n, 1, self.side, self.side, dtype=M.dtype, device=M.device)

        flat_x = Xg.reshape(n, self.side * self.side)
        flat_m = Mg.reshape(n, self.side * self.side)
        flat_x[:, : self.n_features] = X
        flat_m[:, : self.n_features] = M
        return Xg, Mg


def build_m1(**kwargs) -> IDSMTranBinary:
    return IDSMTranBinary(side=12, in_channels=1, **kwargs)


def build_m2(**kwargs) -> IDSMTranBinary:
    return IDSMTranBinary(side=15, in_channels=1, **kwargs)


def build_m3(**kwargs) -> IDSMTranBinary:
    return IDSMTranBinary(side=9, in_channels=2, **kwargs)


# ---------------------------------------------------------------------------
# Synthetic-only smoke test (bounded forward/backward, no optimizer step).
# ---------------------------------------------------------------------------
def focal_loss(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    ce = F.cross_entropy(logits, target, reduction="none")
    pt = torch.exp(-ce)
    return ((1.0 - pt) ** gamma * ce).mean()


def smoke_test_model(
    model: IDSMTranBinary,
    x: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    batch: int | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).float()
    model.train()
    x = x.to(device)
    if mask is not None:
        mask = mask.to(device)
    target = torch.zeros(batch if batch is not None else x.shape[0],
                         dtype=torch.long, device=device)

    torch.cuda.reset_peak_memory_stats()
    logits_shape = None
    try:
        logits = model(x, mask=mask)
        if tuple(logits.shape) != (x.shape[0], model.n_classes):
            raise AssertionError(
                "logits shape %s != expected (%d, %d)"
                % (tuple(logits.shape), x.shape[0], model.n_classes)
            )
        logits_shape = tuple(logits.shape)
        loss = focal_loss(logits, target, gamma=2.0)
        loss.backward()
        ok = True
        err = None
    except Exception as exc:  # noqa: BLE001
        ok = False
        err = repr(exc)
    finally:
        peak_alloc = torch.cuda.memory_allocated() / (1024 ** 2)
        peak_reserved = torch.cuda.memory_reserved() / (1024 ** 2)
        max_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
        max_reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
        del x, mask, target, model
        if "logits" in locals():
            del logits
        if "loss" in locals():
            del loss
        torch.cuda.empty_cache()

    return {
        "ok": ok,
        "error": err,
        "allocated_mib": round(peak_alloc, 3),
        "reserved_mib": round(peak_reserved, 3),
        "peak_allocated_mib": round(max_alloc, 3),
        "peak_reserved_mib": round(max_reserved, 3),
        "logits_shape": logits_shape,
    }


def run_smoke_tests() -> dict:
    results = {}
    # M1
    m1 = build_m1()
    x1 = torch.zeros(128, 1, 12, 12, dtype=torch.float32)
    results["M1"] = smoke_test_model(m1, x1, batch=128)
    results["M1"]["params"] = m1.n_params()
    results["M1"]["input_shape"] = (128, 1, 12, 12)
    # M2
    m2 = build_m2()
    x2 = torch.zeros(64, 1, 15, 15, dtype=torch.float32)
    results["M2"] = smoke_test_model(m2, x2, batch=64)
    results["M2"]["params"] = m2.n_params()
    results["M2"]["input_shape"] = (64, 1, 15, 15)
    # M3
    m3 = build_m3()
    adapter = M3Adapter(side=9, n_features=12)
    X3 = torch.zeros(128, 12, dtype=torch.float32)
    M3 = torch.zeros(128, 12, dtype=torch.uint8)
    Xg3, Mg3 = adapter.adapt(X3, M3)
    results["M3"] = smoke_test_model(m3, Xg3, mask=Mg3, batch=128)
    results["M3"]["params"] = m3.n_params()
    results["M3"]["input_shape"] = (128, 1, 9, 9)
    results["M3"]["mask_shape"] = (128, 1, 9, 9)
    return results


if __name__ == "__main__":
    import json

    print("IDSMTranBinary synthetic smoke test", flush=True)
    print("torch:", torch.__version__, flush=True)
    print("cuda:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0), flush=True)
    for name, res in run_smoke_tests().items():
        print("%s: params=%d ok=%s err=%s peak_alloc=%.2f MiB peak_reserved=%.2f MiB"
              % (name, res["params"], res["ok"], res["error"],
                 res["peak_allocated_mib"], res["peak_reserved_mib"]), flush=True)
