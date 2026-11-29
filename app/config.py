from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

YOLO_MODEL_PATH = MODELS_DIR / "best.pt"
CONFIDENCE_THRESHOLD = 0.25
IMAGE_SIZE = 640
DEVICE = "cpu"

# Leave as None until the team's exact U-Net architecture and preprocessing
# have been provided and implemented in app/segmenter.py.
