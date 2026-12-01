
import json

import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd

from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from app.config import (
    DATASET_PROCESSED_DIR,
    MODEL_DIR,
    OUTPUT_DIR,
    CLASS_NAMES,
    IMAGE_SIZE,
    BATCH_SIZE,
    SEED,
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

def load_datasets():

    common = {
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "label_mode": "categorical",
        "class_names": CLASS_NAMES,
        "seed": SEED,
    }

    train_dir = DATASET_PROCESSED_DIR / "train"
    val_dir = DATASET_PROCESSED_DIR / "validation"

    if not train_dir.exists():
        raise FileNotFoundError(
            f"Dataset train tidak ditemukan: {train_dir}"
        )

    if not val_dir.exists():
        raise FileNotFoundError(
            f"Dataset validation tidak ditemukan: {val_dir}"
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        shuffle=True,
        **common,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        shuffle=False,
        **common,
    )

    if train_ds.class_names != CLASS_NAMES:
        raise ValueError("Urutan kelas training tidak sesuai.")

    if val_ds.class_names != CLASS_NAMES:
        raise ValueError("Urutan kelas validation tidak sesuai.")

    return train_ds, val_ds


# ==========================================
# 2. BUILD MODEL
# ==========================================

def build_model(num_classes):

    inputs = layers.Input(
        shape=(*IMAGE_SIZE, 3),
        name="input_image"
    )

    # Augmentasi hanya aktif saat training.
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.05)(x)
    x = layers.RandomZoom(0.10)(x)

    # Preprocessing MobileNetV2.
    x = preprocess_input(x)

    base = MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )

    base.trainable = False

    x = base(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.30)(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="classification_output"
    )(x)

    model = Model(inputs, outputs)

    return model, base


# ==========================================
# 3. CALLBACKS
# ==========================================

def create_callbacks(checkpoint_path):

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


# ==========================================
# 4. GABUNGKAN HISTORY
# ==========================================

def combine_history(history1, history2):

    combined = {}

    for metric in ["accuracy", "loss", "val_accuracy", "val_loss"]:

        values1 = history1.history.get(metric, [])
        values2 = history2.history.get(metric, [])

        combined[metric] = values1 + values2

    return combined


# ==========================================
# 5. GRAFIK TRAINING DAN VALIDATION
# ==========================================

def plot_training_history(
    history1,
    history2,
    best_stage
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    history = combine_history(
        history1,
        history2
    )

    total_epochs = len(history["accuracy"])
    epochs = range(1, total_epochs + 1)

    stage1_epochs = len(
        history1.history["accuracy"]
    )

    # Simpan riwayat ke CSV.
    df = pd.DataFrame({
        "epoch": list(epochs),
        "stage": [
            "transfer_learning"
            if epoch <= stage1_epochs
            else "fine_tuning"
            for epoch in epochs
        ],
        "accuracy": history["accuracy"],
        "val_accuracy": history["val_accuracy"],
        "loss": history["loss"],
        "val_loss": history["val_loss"],
    })

    df.to_csv(
        OUTPUT_DIR / "training_history.csv",
        index=False
    )

    # Grafik accuracy.
    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.axvline(
        x=stage1_epochs + 0.5,
        linestyle="--",
        label="Fine-tuning starts"
    )

    plt.title("MobileNetV2 Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "training_validation_accuracy.png",
        dpi=300
    )

    plt.close()

    # Grafik loss.
    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history["loss"],
        label="Training Loss"
    )

    plt.plot(
        epochs,
        history["val_loss"],
        label="Validation Loss"
    )

    plt.axvline(
        x=stage1_epochs + 0.5,
        linestyle="--",
        label="Fine-tuning starts"
    )

    plt.title("MobileNetV2 Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "training_validation_loss.png",
        dpi=300
    )

    plt.close()

    print("\nGrafik dan riwayat training berhasil disimpan.")
    print("Best stage:", best_stage)


# ==========================================
# 6. MAIN TRAINING
# ==========================================

def main():

    tf.keras.utils.set_random_seed(SEED)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Kelas:", CLASS_NAMES)
    print("Jumlah kelas:", len(CLASS_NAMES))
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)

    if len(CLASS_NAMES) != 3:
        raise ValueError(
            "SkinSense harus menggunakan 3 kelas."
        )

    train_ds, val_ds = load_datasets()

    autotune = tf.data.AUTOTUNE

    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    model, base = build_model(
        len(CLASS_NAMES)
    )

    stage1_checkpoint = (
        MODEL_DIR / "stage1_best.weights.h5"
    )

    stage2_checkpoint = (
        MODEL_DIR / "stage2_best.weights.h5"
    )

    final_checkpoint = (
        MODEL_DIR / "mobilenetv2_skin_model.keras"
    )

    # ======================================
    # STAGE 1: TRANSFER LEARNING
    # ======================================

    print("\n================================")
    print("STAGE 1: TRANSFER LEARNING")
    print("================================")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-3
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        callbacks=create_callbacks(
            stage1_checkpoint
        ),
    )

    # Muat bobot terbaik tahap 1.
    model.load_weights(stage1_checkpoint)

    stage1_loss, stage1_accuracy = model.evaluate(
        val_ds,
        verbose=0
    )

    print("\nHasil Transfer Learning:")
    print(f"Validation loss: {stage1_loss:.4f}")
    print(f"Validation accuracy: {stage1_accuracy:.4f}")

    # ======================================
    # STAGE 2: FINE-TUNING
    # ======================================

    print("\n================================")
    print("STAGE 2: FINE-TUNING")
    print("================================")

    base.trainable = True

    # Bekukan semua layer kecuali 20 terakhir.
    for layer in base.layers[:-20]:
        layer.trainable = False

    # Batch Normalization tetap dibekukan.
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-5
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=create_callbacks(
            stage2_checkpoint
        ),
    )

    # Muat bobot terbaik tahap 2.
    model.load_weights(stage2_checkpoint)

    stage2_loss, stage2_accuracy = model.evaluate(
        val_ds,
        verbose=0
    )

    print("\nHasil Fine-tuning:")
    print(f"Validation loss: {stage2_loss:.4f}")
    print(f"Validation accuracy: {stage2_accuracy:.4f}")

    # ======================================
    # PILIH MODEL TERBAIK
    # ======================================

    if stage2_loss < stage1_loss:

        print("\nModel terbaik: Fine-tuning")

        best_stage = "fine_tuning"
        best_loss = stage2_loss
        best_accuracy = stage2_accuracy

    else:

        print("\nModel terbaik: Transfer Learning")

        model.load_weights(stage1_checkpoint)

        best_stage = "transfer_learning"
        best_loss = stage1_loss
        best_accuracy = stage1_accuracy

    # ======================================
    # SIMPAN MODEL
    # ======================================

    model.save(final_checkpoint)

    with open(
        MODEL_DIR / "class_names.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            CLASS_NAMES,
            file,
            indent=2
        )

    # Simpan metadata hasil training.
    metadata = {
        "model": "MobileNetV2",
        "classes": CLASS_NAMES,
        "image_size": list(IMAGE_SIZE),
        "best_stage": best_stage,
        "validation_loss": float(best_loss),
        "validation_accuracy": float(best_accuracy),
    }

    with open(
        MODEL_DIR / "training_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2
        )

    # Buat grafik kedua tahap.
    plot_training_history(
        history1,
        history2,
        best_stage
    )

    # Hapus checkpoint sementara.
    for checkpoint in [
        stage1_checkpoint,
        stage2_checkpoint
    ]:

        if checkpoint.exists():
            checkpoint.unlink()

    print("TRAINING SELESAI")
    print("================================")

    print("Model terbaik:", best_stage)
    print("Validation loss:", best_loss)
    print("Validation accuracy:", best_accuracy)

    print("Model:", final_checkpoint)
    print("Grafik:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
