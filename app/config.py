from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_RAW_DIR = BASE_DIR / "dataset" / "raw"
DATASET_PROCESSED_DIR = BASE_DIR / "dataset" / "processed"

MODEL_DIR = BASE_DIR / "app" / "models"
OUTPUT_DIR = BASE_DIR / "training" / "outputs"

CLASS_NAMES = ["dry", "normal", "oily"]
NUM_CLASSES = len(CLASS_NAMES)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}