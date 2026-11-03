# IDS-MTran Console (v2, Gate 2D models)

FastAPI + PyTorch backend, React frontend (prebuilt into `backend/static`). The console serves the seven
trained Gate 2D checkpoints for both tasks:

| Task | Model | Input | Data |
|---|---|---|---|
| 1 · binary (Normal / Attack) | `task1_m1` | M1, 12×12 | NSL-KDD |
| 1 · binary | `task1_m2` | M2, 15×15 | UNSW-NB15 |
| 1 · binary | `task1_m3_b1` (primary), `task1_m3_b2` (mask ablation) | M3, 9×9 | both |
| 2 · attack family | `task2_m1` (4 classes) | M1 | NSL-KDD |
| 2 · attack family | `task2_m2` (6 classes) | M2 | UNSW-NB15 |
| 2 · attack family | `task2_m3` (6 classes) | M3 | both |

Upload raw NSL-KDD records (41 fields, optional label + difficulty, as in `KDDTrain+.txt`) or raw UNSW-NB15
records (47 fields, optional `attack_cat` + `Label`, as in `UNSW-NB15_1..4.csv`). A header row is optional. The
console detects the dataset, rebuilds the exact training inputs and runs every model that applies. The verdict
shown is the dataset specialist's (Task 1 argmax, then the Task 2 family); M3's opinion and agreement are shown
alongside.

## Run (Windows)
Double-click `run_windows.bat`, then open http://localhost:8000.
It uses `D:\AI_projects\cyber\ids-mtran\venv` (GPU) if that venv has fastapi/uvicorn installed, otherwise the CPU
venv in `backend\.venv` (created and filled from `requirements.txt` on first run).

## Pages
- **Analyze traffic**: one-click validation samples, CSV upload or pasted rows; per-model counts, label-based
  scores and confusion matrices when labels are present; downloadable per-row results.
- **Inspect one flow**: all model answers for one record, class probabilities, occlusion explanation, the 12 M3 features.
- **Results**: sealed-test results for all models, per-class Task 2 tables and confusion matrices, epoch curves.
- **Models**: checkpoint hashes, selected epochs and the parity report.
- **Full report** (`/report`): the complete Task 1 + Task 2 report.

## What is in the box
- `backend/models/<id>/best.pt` + `sealed_test_report.json` + `epochs.json` (copied by `tools/collect_runs.py`,
  SHA-256 checked against `models/registry.json` at copy time and at start-up)
- `backend/model_src/ids_mtran_binary_gj.py`: the training architecture file (SHA-256 `b93039ea…a256a`, checked at start-up)
- `backend/models/gate2d_params.json`: train-fitted vocabularies and scalers from the Gate 2D manifest (`tools/export_gate2d_params.py`)
- `backend/app/gate2d.py`: raw row → M1/M2/M3 input, a port of the Gate 2D materializer
- `backend/data/samples/`: validation rows in raw format (`tools/make_samples.py`); sealed test rows are never used
- `backend/data/reports/`: Task 2 audits, `parity_report.json`, `ids_mtran_full_report.html` (`tools/build_report.py`)

## Verify (run after any change to preprocessing or models)
```
cd backend
D:\AI_projects\cyber\ids-mtran\venv\Scripts\python.exe tools\parity_check.py
```
Re-reads every validation row from the raw dataset files by `row_id`, pushes it through the console's own parser and
transform, and requires bit-identical tensors; then compares the console's predictions with the validation metrics
stored in each checkpoint.

## Rebuild after retraining
```
cd backend
python tools\collect_runs.py && python tools\export_gate2d_params.py && python tools\parity_check.py && python tools\build_report.py
```
Frontend: `cd frontend && npm install && npm run build`, then copy `frontend\dist` to `backend\static`
(`npm run dev` proxies `/api` to :8000 during development).

## Honest-use notes
- Results are for the internal Gate 2D test partitions (NSL-KDD rows come from `KDDTrain+`, not `KDDTest+`).
- Task 2 on UNSW-NB15 is limited by identical inputs carrying different labels (DoS / Exploits / Backdoors).
- Explanations are occlusion sensitivity (blank one feature group, measure the log-odds change), not SHAP.
- The previous Run 4 / demo console is preserved at `..\ids-mtran-web_backup_before_v2_20261025`.
