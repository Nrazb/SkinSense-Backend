
import json

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from app.config import (
    DATASET_PROCESSED_DIR,
    MODEL_DIR,
    OUTPUT_DIR,
    CLASS_NAMES,
    IMAGE_SIZE,
    BATCH_SIZE,
)


def main():

    model_path = MODEL_DIR / "mobilenetv2_skin_model.keras"
    class_path = MODEL_DIR / "class_names.json"

    if not model_path.exists():
        raise FileNotFoundError(
            "Model belum tersedia. "
            "Jalankan train_mobilenetv2.py terlebih dahulu."
        )

    if not class_path.exists():
        raise FileNotFoundError(
            "class_names.json tidak ditemukan."
        )

    # Muat model
    model = tf.keras.models.load_model(model_path)

    with open(class_path, encoding="utf-8") as f:
        class_names = json.load(f)

    if class_names != CLASS_NAMES:
        raise ValueError(
            f"Urutan kelas model {class_names} "
            f"tidak sama dengan konfigurasi {CLASS_NAMES}."
        )

    print("Kelas evaluasi:", class_names)

    test_dir = DATASET_PROCESSED_DIR / "test"

    if not test_dir.exists():
        raise FileNotFoundError(
            f"Folder test tidak ditemukan: {test_dir}"
        )

    # Load test dataset
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
        class_names=class_names,
    )

    # Label sebenarnya
    y_true = np.concatenate([
        labels.numpy()
        for _, labels in test_ds
    ])

    # Prediksi model
    probabilities = model.predict(test_ds, verbose=1)

    y_pred = np.argmax(
        probabilities,
        axis=1,
    )

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    report_dir = OUTPUT_DIR / "reports"
    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = report_dir / "classification_report.txt"

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    # Simpan classification report dalam CSV
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report_dict).transpose().to_csv(
        report_dir / "classification_report.csv"
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    disp.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=30,
        colorbar=False,
    )

    plt.title("Confusion Matrix - SkinSense Test Set")
    plt.tight_layout()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cm_path = OUTPUT_DIR / "confusion_matrix.png"

    plt.savefig(
        cm_path,
        dpi=160,
    )

    plt.close()

    # Accuracy keseluruhan
    accuracy = np.mean(y_true == y_pred)

    # Simpan hasil prediksi setiap gambar
    file_paths = test_ds.file_paths

    prediction_rows = []

    for i, file_path in enumerate(file_paths):
        prediction_rows.append({
            "file": file_path,
            "actual_class": class_names[y_true[i]],
            "predicted_class": class_names[y_pred[i]],
            "confidence": float(np.max(probabilities[i])),
            "correct": bool(y_true[i] == y_pred[i]),
        })

    prediction_path = report_dir / "test_predictions.csv"

    pd.DataFrame(prediction_rows).to_csv(
        prediction_path,
        index=False,
    )

    print("\nHASIL EVALUASI MODEL")
    print("================================")
    print("Jumlah data test:", len(y_true))
    print("Jumlah kelas:", len(class_names))
    print("Kelas:", class_names)
    print(f"Test accuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(report)

    print("Classification report:", report_path)
    print("Confusion matrix:", cm_path)
    print("Hasil prediksi:", prediction_path)


if __name__ == "__main__":
    main()
