from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
LABELS_CSV = DATA_DIR / "labels.csv"

MODELS_DIR = ROOT / "models"
RUNS_DIR = MODELS_DIR / "runs"

LOGS_DIR = ROOT / "logs"
STATUS_FILE = LOGS_DIR / "status.json"
TRAIN_LOG = LOGS_DIR / "train.log"
PID_FILE = LOGS_DIR / "train.pid"

OUTPUT_DIR = ROOT / "outputs"

BASE_MODELS = {
    "TrOCR base (more accurate, ~330M params)": "microsoft/trocr-base-handwritten",
    "TrOCR small (faster, ~60M params)": "microsoft/trocr-small-handwritten"
}
DEFAULT_BASE_MODEL = "microsoft/trocr-base-handwritten"

MAX_LABEL_LEN = 64
MIN_SAMPLES = 10

def ensure_dirs() -> None:
    for d in (IMAGES_DIR, RUNS_DIR, LOGS_DIR, OUTPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)