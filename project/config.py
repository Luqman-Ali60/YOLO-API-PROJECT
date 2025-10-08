# app/config.py
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent        # -> app/
PROJECT_ROOT = BASE_DIR.parent                    # -> project root

# Model placed in app/models/best.pt
MODEL_PATH = BASE_DIR / "models" / "best.pt"

# Upload & results directories at project root
UPLOAD_DIR = PROJECT_ROOT / "uploads"
RESULTS_DIR = PROJECT_ROOT / "results"

# Create dirs if missing
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Confidence threshold for YOLO detections
CONF_THRESHOLD = 0.25
