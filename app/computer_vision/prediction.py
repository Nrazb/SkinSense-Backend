import numpy as np
import tensorflow as tf

from pathlib import Path

from app.config import MODEL_DIR, CLASS_NAMES
from app.computer_vision.preprocessing import FacePreprocessor

# Status yang dihasilkan oleh FacePreprocessor.process_image()
VALID_STATUSES = {
    "face_cropped",
    "face_detected_no_crop",
    "closeup_no_crop",
}

class SkinPredictor:

    def __init__(self):
        self.model_path = MODEL_DIR / "mobilenetv2_skin_model.keras"

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model tidak ditemukan: {self.model_path}"
            )

        self.model = tf.keras.models.load_model(self.model_path)

        self.class_names = CLASS_NAMES
        self.preprocessor = FacePreprocessor()

        if self.model.output_shape[-1] != len(self.class_names):
            raise ValueError(
                "Jumlah output model tidak sesuai dengan jumlah kelas."
            )

    def predict(self, image_path):
        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Gambar tidak ditemukan: {image_path}")

        result = self.preprocessor.process(str(image_path))

        if not isinstance(result, dict):
            raise ValueError(
                "Output preprocessing harus berupa dictionary.")

        if result.get("status") not in VALID_STATUSES:
            raise ValueError(
                f"Preprocessing gagal: {result.get('status')}")

        image = result.get("processed")

        if image is None:
            raise ValueError("Gambar hasil preprocessing kosong.")

        image = np.asarray(image)

        # Ukuran sudah dijamin 224x224 oleh resize_with_padding.
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(
                "Gambar harus memiliki 3 channel RGB."
            )

        image = image.astype("float32")
        image = np.expand_dims(image, axis=0)

        predictions = self.model.predict(
            image,
            verbose=0
        )[0]

        predicted_index = int(np.argmax(predictions))

        return {
            "skin_type": self.class_names[predicted_index],
            "confidence": round(
                float(predictions[predicted_index]) * 100, 2
            ),
            "probabilities": {
                class_name: round(float(probability) * 100, 2)
                for class_name, probability in zip(
                    self.class_names,
                    predictions
                )
            }
        }