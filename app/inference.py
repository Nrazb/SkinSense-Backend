import json
import numpy as np
import tensorflow as tf
from app.config import MODEL_DIR
from app.computer_vision.preprocessing import FacePreprocessor

class SkinClassifier:
    def __init__(self):
        model_path = MODEL_DIR / "mobilenetv2_skin_model.keras"
        if not model_path.exists():
            raise FileNotFoundError("Model belum tersedia. Jalankan training terlebih dahulu.")
        self.model = tf.keras.models.load_model(model_path)
        with open(MODEL_DIR / "class_names.json", encoding="utf-8") as f:
            self.class_names = json.load(f)
        self.preprocessor = FacePreprocessor()

    def predict(self, image_path):
        result = self.preprocessor.process(image_path)
        batch = np.expand_dims(result["processed"].astype("float32"), axis=0)
        probabilities = self.model.predict(batch, verbose=0)[0]
        best_idx = int(np.argmax(probabilities))
        return {
            "skin_type": self.class_names[best_idx],
            "confidence": float(probabilities[best_idx]),
            "probabilities": {
                name: float(prob) for name, prob in zip(self.class_names, probabilities)
            },
            "preprocessing_status": result["status"]
        }
