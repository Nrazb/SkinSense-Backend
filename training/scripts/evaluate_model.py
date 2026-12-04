import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)
import tensorflow as tf

from app.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DATASET_PROCESSED_DIR,
    IMAGE_SIZE,
    MODEL_DIR,
    OUTPUT_DIR,
)


def main():
    model_path = MODEL_DIR / "mobilenetv2_skin_model.keras"
    class_path = MODEL_DIR / "class_names.json"

    if not model_path.exists():
        raise FileNotFoundError("Model belum tersedia. Jalankan train_mobilenetv2.py terlebih dahulu.")
    if not class_path.exists():
        raise FileNotFoundError("class_names.json tidak ditemukan.")

    model = tf.keras.models.load_model(model_path)

    with open(class_path, encoding="utf-8") as f:
        class_names = json.load(f)

    if class_names != CLASS_NAMES:
        raise ValueError(f"Urutan kelas model {class_names} tidak sesuai dengan {CLASS_NAMES}.")

    test_dir = DATASET_PROCESSED_DIR / "test"
    if not test_dir.exists():
        raise FileNotFoundError(f"Folder test tidak ditemukan: {test_dir}")

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
        class_names=class_names,
    )

    y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    probabilities = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    report_dir = OUTPUT_DIR / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    report_path = report_dir / "classification_report.txt"
    report_path.write_text(report, encoding="utf-8")

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report_dict).transpose().to_csv(report_dir / "classification_report.csv")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=30, colorbar=False)
    plt.title("Confusion Matrix - SkinSense Test Set")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    accuracy = float(np.mean(y_true == y_pred))
    file_paths = test_ds.file_paths
    prediction_rows = [
        {
            "file": file_paths[i],
            "actual_class": class_names[y_true[i]],
            "predicted_class": class_names[y_pred[i]],
            "confidence": float(np.max(probabilities[i])),
            "correct": bool(y_true[i] == y_pred[i]),
        }
        for i in range(len(file_paths))
    ]
    pd.DataFrame(prediction_rows).to_csv(report_dir / "test_predictions.csv", index=False)

    print("\nHASIL EVALUASI MODEL")
    print("Jumlah data test:", len(y_true))
    print(f"Test accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)


if __name__ == "__main__":
    main()