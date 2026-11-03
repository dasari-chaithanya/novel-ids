import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
MODEL_SRC_DIR = ROOT / "model_src"          # ids_mtran_binary_gj.py (training architecture, SHA-pinned)
DATA_DIR = ROOT / "data"
RESULTS_DIR = DATA_DIR / "results"
REPORTS_DIR = DATA_DIR / "reports"          # Task 2 audits + the full HTML report
SAMPLES_DIR = DATA_DIR / "samples"          # validation rows in raw dataset format
DB_PATH = DATA_DIR / "history.db"
STATIC_DIR = ROOT / "static"                # built frontend
REGISTRY_PATH = MODELS_DIR / "registry.json"
PARAMS_PATH = MODELS_DIR / "gate2d_params.json"

MAX_BATCH_ROWS = int(os.environ.get("IDS_MAX_ROWS", 100_000))
INFER_BATCH = int(os.environ.get("IDS_INFER_BATCH", 2048))

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
