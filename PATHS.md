# Paths to set before running

The scripts are released exactly as they produced the paper's results, so they still name the folders of the
authors' machine. Change these constants (one line each) to your checkout. Nothing else in the code is
machine-specific.

| File | Constant | Authors' value | Set it to |
|---|---|---|---|
| `src/ids_v2_train.py` | `FRAMEWORK` | `C:\IDS_task1_binary\ids_v2_framework` | this repository's root (runs and results are written under it) |
| `src/ids_v2_train.py` | `IMPL` | `...\gate3j_engine_remediation_...\implementation` | `src` (it holds `ids_mtran_binary_gj.py`) |
| `src/ids_v2_train.py` | `DATA` | `C:\IDS_task1_binary\phase2_gate2d_materialized_r2` | the folder where `gate2d_materialize.py` wrote the partitions |
| `src/paper_experiments.py` | `RAW_NSL` | `D:\AI_projects\cyber\IDS\cross_dataset\data\raw\NSL-KDD` | `data/raw/NSL-KDD` |
| `src/paper_experiments.py` | `WEB` | `D:\AI_projects\cyber\IDS\ids-mtran-web\backend` | `web_console/backend` (KDDTest+ encoder) |
| `src/paper_experiments.py` | M2 Task 1 run path in `mtran_dir` | `C:\IDS_task1_binary\m2_fp16_fused_experiment_...` | `runs/task1_binary/M2/train_clip_cosine_lr5e4` |
| `src/audit_task2_labels.py` | `DATA`, `RAW`, `OUT` | as above | your partitions, `data/raw`, `results/audits` |
| `src/audit_task2_conflicts.py`, `src/build_task2_labels.py` | `OUT` | `C:\IDS_task1_binary\ids_v2_framework\...` | `results/audits`, your label folder |
| `src/make_paper_assets.py` | `FW`, `M2DIAG`, `OUT` | as above | repository root, `runs/m2_divergence_diagnostic`, `paper` |
| `src/make_scorecard_data.py` | `R`, `M2DIAG` | as above | `runs` + `results`, `runs/task1_binary/M2/...` |
| `web_console/backend/tools/parity_check.py` | `GATE2D`, `RAW` | as above | your partitions, `data/raw` |
| `gate2d/gate2d_materialize.py` | raw input and output folders (top of file) | the authors' folders | `data/raw`, your partition folder |

In this release, results that the scripts write to `runs/paper_*` are stored under `results/paper_*`; point the
analysis scripts at `results` or copy them back to `runs` before re-running a later stage.
