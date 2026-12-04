import json
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Model, layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from app.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DATASET_PROCESSED_DIR,
    IMAGE_SIZE,
    MODEL_DIR,
    OUTPUT_DIR,
    SEED,
)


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
        raise FileNotFoundError(f"Dataset train tidak ditemukan: {train_dir}")
    if not val_dir.exists():
        raise FileNotFoundError(f"Dataset validation tidak ditemukan: {val_dir}")

    train_ds = tf.keras.utils.image_dataset_from_directory(train_dir, shuffle=True, **common)
    val_ds = tf.keras.utils.image_dataset_from_directory(val_dir, shuffle=False, **common)

    if train_ds.class_names != CLASS_NAMES or val_ds.class_names != CLASS_NAMES:
        raise ValueError("Urutan kelas dataset tidak sesuai dengan CLASS_NAMES.")

    return train_ds, val_ds


def build_model(num_classes):
    inputs = layers.Input(shape=(*IMAGE_SIZE, 3), name="input_image")

    # Augmentasi ringan agar skala pori dan kilap kulit tidak terdistorsi.
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.02)(x)
    x = layers.RandomZoom(0.03)(x)
    x = layers.RandomBrightness(0.08)(x)
    x = layers.RandomContrast(0.08)(x)

    x = preprocess_input(x)

    base = MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classification_output")(x)

    return Model(inputs, outputs), base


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
            patience=6,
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


def combine_history(history1, history2):
    combined = {}
    for metric in ["accuracy", "loss", "val_accuracy", "val_loss"]:
        combined[metric] = history1.history.get(metric, []) + history2.history.get(metric, [])
    return combined


def plot_training_history(history1, history2, best_stage):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    history = combine_history(history1, history2)
    total_epochs = len(history["accuracy"])
    epochs = range(1, total_epochs + 1)
    stage1_epochs = len(history1.history["accuracy"])

    df = pd.DataFrame({
        "epoch": list(epochs),
        "stage": [
            "transfer_learning" if epoch <= stage1_epochs else "fine_tuning"
            for epoch in epochs
        ],
        "accuracy": history["accuracy"],
        "val_accuracy": history["val_accuracy"],
        "loss": history["loss"],
        "val_loss": history["val_loss"],
    })
    df.to_csv(OUTPUT_DIR / "training_history.csv", index=False)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["accuracy"], label="Training Accuracy")
    plt.plot(epochs, history["val_accuracy"], label="Validation Accuracy")
    plt.axvline(x=stage1_epochs + 0.5, linestyle="--", label="Fine-tuning starts")
    plt.title("MobileNetV2 Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "training_validation_accuracy.png", dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["loss"], label="Training Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")
    plt.axvline(x=stage1_epochs + 0.5, linestyle="--", label="Fine-tuning starts")
    plt.title("MobileNetV2 Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "training_validation_loss.png", dpi=300)
    plt.close()

    print("\nBest stage:", best_stage)


def main():
    tf.keras.utils.set_random_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if len(CLASS_NAMES) != 3:
        raise ValueError("SkinSense harus menggunakan 3 kelas.")

    train_ds, val_ds = load_datasets()
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    model, base = build_model(len(CLASS_NAMES))

    stage1_checkpoint = MODEL_DIR / "stage1_best.weights.h5"
    stage2_checkpoint = MODEL_DIR / "stage2_best.weights.h5"
    final_checkpoint = MODEL_DIR / "mobilenetv2_skin_model.keras"

    print("\n=== STAGE 1: TRANSFER LEARNING ===")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        callbacks=create_callbacks(stage1_checkpoint),
    )
    model.load_weights(stage1_checkpoint)
    stage1_loss, stage1_accuracy = model.evaluate(val_ds, verbose=0)

    print("\n=== STAGE 2: FINE-TUNING ===")
    base.trainable = True
    for layer in base.layers[:-45]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        callbacks=create_callbacks(stage2_checkpoint),
    )
    model.load_weights(stage2_checkpoint)
    stage2_loss, stage2_accuracy = model.evaluate(val_ds, verbose=0)

    if stage2_loss < stage1_loss:
        best_stage = "fine_tuning"
        best_loss = stage2_loss
        best_accuracy = stage2_accuracy
    else:
        model.load_weights(stage1_checkpoint)
        best_stage = "transfer_learning"
        best_loss = stage1_loss
        best_accuracy = stage1_accuracy

    model.save(final_checkpoint)

    with open(MODEL_DIR / "class_names.json", "w", encoding="utf-8") as file:
        json.dump(CLASS_NAMES, file, indent=2)

    metadata = {
        "model": "MobileNetV2",
        "classes": CLASS_NAMES,
        "image_size": list(IMAGE_SIZE),
        "best_stage": best_stage,
        "validation_loss": float(best_loss),
        "validation_accuracy": float(best_accuracy),
    }
    with open(MODEL_DIR / "training_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    plot_training_history(history1, history2, best_stage)

    for checkpoint in [stage1_checkpoint, stage2_checkpoint]:
        if checkpoint.exists():
            checkpoint.unlink()

    print("\nTRAINING SELESAI")
    print("Model terbaik:", best_stage)
    print(f"Validation loss: {best_loss:.4f} | Validation accuracy: {best_accuracy:.4f}")


if __name__ == "__main__":
    main()