import csv
from pathlib import Path
import shutil
import cv2
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

from app.computer_vision.features import extract_features, make_feature_visuals
from app.computer_vision.preprocessing import FacePreprocessor
from app.config import (
    CLASS_NAMES,
    DATASET_PROCESSED_DIR,
    IMAGE_SIZE,
    OUTPUT_DIR,
    SUPPORTED_EXTENSIONS,
)

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_SPLIT_DIR = BASE_DIR / "dataset" / "split"
SPLITS = ["train", "validation", "test"]


def main():
    processor = FacePreprocessor()
    log_rows = []
    feature_rows = []

    review_dir = OUTPUT_DIR / "preprocessing_review"
    visual_dir = OUTPUT_DIR / "visualizations"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for directory in [DATASET_PROCESSED_DIR, review_dir, visual_dir]:
        if directory.exists():
            shutil.rmtree(directory)

    review_dir.mkdir(parents=True, exist_ok=True)
    visual_dir.mkdir(parents=True, exist_ok=True)

    review_file = review_dir / "review_files.txt"
    review_file.write_text("", encoding="utf-8")

    if not DATASET_SPLIT_DIR.exists():
        raise FileNotFoundError(f"Dataset split tidak ditemukan: {DATASET_SPLIT_DIR}")

    for split in SPLITS:
        for cls in CLASS_NAMES:
            src_dir = DATASET_SPLIT_DIR / split / cls
            if not src_dir.exists():
                raise FileNotFoundError(f"Folder dataset tidak ditemukan: {src_dir}")

    for split in SPLITS:
        for cls in CLASS_NAMES:
            src_dir = DATASET_SPLIT_DIR / split / cls
            dst_dir = DATASET_PROCESSED_DIR / split / cls
            dst_dir.mkdir(parents=True, exist_ok=True)

            images = [
                p for p in src_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            ]
            print(f"\nMemproses {split}/{cls}: {len(images)} gambar")

            visual_created = False

            for image_path in tqdm(images, desc=f"{split}/{cls}"):
                relative_name = image_path.relative_to(src_dir)
                out_path = dst_dir / relative_name.with_suffix(".jpg")
                out_path.parent.mkdir(parents=True, exist_ok=True)

                try:
                    result = processor.process(image_path)
                    processed_image = result["processed"]

                    if processed_image is None:
                        raise ValueError("Hasil preprocessing kosong.")
                    if processed_image.shape[:2] != (IMAGE_SIZE[1], IMAGE_SIZE[0]):
                        raise ValueError("Ukuran hasil preprocessing tidak sesuai.")
                    if processed_image.ndim != 3 or processed_image.shape[-1] != 3:
                        raise ValueError("Gambar harus memiliki 3 channel RGB.")

                    bgr = cv2.cvtColor(processed_image, cv2.COLOR_RGB2BGR)
                    # Kualitas 98 agar detail pori dan kilap kulit tidak terkompresi berat.
                    if not cv2.imwrite(str(out_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 98]):
                        raise RuntimeError("Gagal menyimpan gambar.")

                    status = result.get("status", "success")
                    log_rows.append({
                        "split": split,
                        "class": cls,
                        "file": str(image_path),
                        "status": status,
                        "result": "success",
                    })

                    features = extract_features(processed_image)
                    feature_rows.append({
                        "split": split,
                        "class": cls,
                        "file": str(image_path),
                        **features,
                    })

                    if split == "train" and not visual_created:
                        fig, axes = plt.subplots(1, 4, figsize=(14, 4))
                        keys = ["original", "face", "enhanced", "processed"]
                        titles = ["Original", "Face / Crop", "CLAHE (1.0)", "224x224"]

                        for ax, key, title in zip(axes, keys, titles):
                            ax.imshow(result[key])
                            ax.set_title(title)
                            ax.axis("off")

                        fig.tight_layout()
                        fig.savefig(visual_dir / f"preprocessing_{cls}.png", dpi=140)
                        plt.close(fig)

                        make_feature_visuals(processed_image, visual_dir / f"features_{cls}")
                        visual_created = True

                except Exception as exc:
                    log_rows.append({
                        "split": split,
                        "class": cls,
                        "file": str(image_path),
                        "status": "error",
                        "result": str(exc),
                    })
                    with open(review_file, "a", encoding="utf-8") as f:
                        f.write(f"{image_path} | {exc}\n")

    log_path = OUTPUT_DIR / "preprocessing_log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "class", "file", "status", "result"])
        writer.writeheader()
        writer.writerows(log_rows)

    feature_path = OUTPUT_DIR / "feature_analysis.csv"
    pd.DataFrame(feature_rows).to_csv(feature_path, index=False)

    df = pd.DataFrame(log_rows)
    success = (df["result"] == "success").sum() if not df.empty else 0
    failed = len(df) - success
    print(f"\nPREPROCESSING SELESAI | Total: {len(log_rows)} | Berhasil: {success} | Gagal: {failed}")

    if not df.empty:
        df["berhasil"] = df["result"] == "success"
        summary = (
            df.groupby(["split", "class"])["berhasil"]
            .agg(total="size", berhasil="sum")
            .reset_index()
        )
        summary["ditolak"] = summary["total"] - summary["berhasil"]
        summary.to_csv(OUTPUT_DIR / "preprocessing_summary.csv", index=False)
        print("\n=== RINGKASAN PER SPLIT DAN KELAS ===")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()