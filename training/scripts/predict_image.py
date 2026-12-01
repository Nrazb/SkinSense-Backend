
from pathlib import Path
from app.computer_vision.prediction import SkinPredictor

IMAGE_PATH = Path("dataset/test_images/tes-oily.webp")

def main():
    predictor = SkinPredictor()
    result = predictor.predict(IMAGE_PATH)

    print("\n===== HASIL PREDIKSI SKIN SENSE =====")
    print(f"Jenis kulit : {result['skin_type']}")
    print(f"Confidence  : {result['confidence']}%")

    print("\nProbabilitas setiap kelas:")
    for skin_type, probability in result["probabilities"].items():
        print(f"{skin_type}: {probability}%")


if __name__ == "__main__":
    main()
