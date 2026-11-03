# Deep baselines and IDS-MTran ablations: audit record

Generated 2026-10-31 21:16:47 by `src/deep_experiments.py`.

## Protocol
- Data: Gate 2D M1 (NSL-KDD) train/val; internal sealed test `m1_test.npz` (once per new run); official KDDTest+ (22544 rows, SHA-256 `fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84`).
- KDDTest+ labels: all 38 KDDTest+ attack names map to the four V2 families present in training (unseen attack types such as mscan, apache2, snmpguess join their family); no row excluded; macro-F1 over the 4 classes, all present.
- Training: the frozen v2 runners, unchanged; only the network is swapped. One shared recipe, no per-model tuning.
- Seeds 42-46 for every model; full IDS-MTran = the existing M1 runs (same runner and recipe).
- Paired differences: per seed, variant minus full IDS-MTran on the same rows; 95% interval = t(n-1) * sd / sqrt(n). Seeds measure training variability only; the test rows are shared, so this is not a sampling interval over traffic.

## Variants
- **full**: 317,986 parameters (binary head). 
- **mlp**: 70,274 parameters (binary head). 
- **cnn**: 56,194 parameters (binary head). 
- **lstm_rows**: 53,378 parameters (binary head). 
- **transformer**: 100,226 parameters (binary head). 
- **no_cfe**: 305,506 parameters (binary head). CFE (concat + linear + LayerNorm + residual) replaced by the plain mean of the three branch outputs; removes the fusion layer's parameters.
- **no_pwp**: 317,986 parameters (binary head). PwP (avg-pool + upsample residual, 0 parameters) removed from all three branches; parameter count unchanged.
- **single_branch**: 115,074 parameters (binary head). Only the P2 path (3x3 dilated conv + PwP) and one Transformer branch; no top-down fusion, no CFE; about one third of the encoder parameters.

## Failed configurations (validation only, never test-evaluated)
- **lstm**: 144-cell LSTM: collapsed to the majority class on every seed (val macro-F1 0.3477 binary, 0.1738 family); replaced by lstm_rows before any test or KDDTest+ evaluation. Runs kept in train_paper_lstm_seed*.

## Limitations
- One shared recipe was validated on IDS-MTran (M2); simpler networks might gain from their own tuning, which would need a separate, validation-only tuning experiment.
- Ablations change capacity as well as structure (see notes), so a score change is not proof of a mechanism.
- KDDTest+ mixes unseen attack types, feature shift and a different class mix; it is one shift, not general transfer.
