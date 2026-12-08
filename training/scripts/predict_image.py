import sys
from pathlib import Path

from app.computer_vision.prediction import SkinPredictor

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE = BASE_DIR / "dataset" / "test_images" / "oily.png"


def main():
    image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IMAGE

    predictor = SkinPredictor()
    result = predictor.predict(image_path)

    print("\n===== HASIL PREDIKSI SKIN SENSE =====")
    print(f"Jenis kulit : {result['skin_type']}")
    print(f"Confidence  : {result['confidence']}%")

    print("\nProbabilitas setiap kelas:")
    for skin_type, probability in result["probabilities"].items():
        print(f"{skin_type}: {probability}%")


if __name__ == "__main__":
    main()