import csv
import shutil
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

from app.config import (
    DATASET_PROCESSED_DIR,
    OUTPUT_DIR,
    CLASS_NAMES,
    SUPPORTED_EXTENSIONS,
    IMAGE_SIZE,
)

from app.computer_vision.preprocessing import FacePreprocessor
from app.computer_vision.features import (
    extract_features,
    make_feature_visuals,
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

    # Bersihkan hasil preprocessing sebelumnya
    for directory in [
        DATASET_PROCESSED_DIR,
        review_dir,
        visual_dir,
    ]:
        if directory.exists():
            shutil.rmtree(directory)

    review_dir.mkdir(parents=True, exist_ok=True)
    visual_dir.mkdir(parents=True, exist_ok=True)

    review_file = review_dir / "review_files.txt"
    review_file.write_text("", encoding="utf-8")

    print("Sumber dataset:", DATASET_SPLIT_DIR)
    print("Output preprocessing:", DATASET_PROCESSED_DIR)

    if not DATASET_SPLIT_DIR.exists():
        raise FileNotFoundError(
            f"Dataset split tidak ditemukan: {DATASET_SPLIT_DIR}"
        )

    # Pastikan struktur folder lengkap
    for split in SPLITS:
        for cls in CLASS_NAMES:

            src_dir = DATASET_SPLIT_DIR / split / cls

            if not src_dir.exists():
                raise FileNotFoundError(
                    f"Folder dataset tidak ditemukan: {src_dir}"
                )

    # Proses setiap split dan kelas
    for split in SPLITS:

        for cls in CLASS_NAMES:

            src_dir = DATASET_SPLIT_DIR / split / cls
            dst_dir = DATASET_PROCESSED_DIR / split / cls

            dst_dir.mkdir(parents=True, exist_ok=True)

            images = [
                p for p in src_dir.rglob("*")
                if p.is_file()
                and p.suffix.lower() in SUPPORTED_EXTENSIONS
            ]

            print(
                f"\nMemproses {split}/{cls}: {len(images)} gambar"
            )

            if not images:
                print(
                    f"PERINGATAN: Dataset {split}/{cls} kosong!"
                )

            visual_created = False

            for image_path in tqdm(
                images,
                desc=f"{split}/{cls}"
            ):

                relative_name = image_path.relative_to(src_dir)

                out_path = (
                    dst_dir / relative_name.with_suffix(".jpg")
                )

                out_path.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                try:

                    # Preprocessing
                    result = processor.process(image_path)

                    processed_image = result["processed"]

                    if processed_image is None:
                        raise ValueError(
                            "Hasil preprocessing kosong."
                        )

                    if processed_image.shape[:2] != (
                        IMAGE_SIZE[1],
                        IMAGE_SIZE[0]
                    ):
                        raise ValueError(
                            "Ukuran hasil preprocessing tidak sesuai."
                        )

                    if processed_image.ndim != 3:
                        raise ValueError(
                            "Format gambar bukan RGB."
                        )

                    if processed_image.shape[-1] != 3:
                        raise ValueError(
                            "Gambar harus memiliki 3 channel."
                        )

                    # Simpan hasil dalam format JPG
                    bgr = cv2.cvtColor(
                        processed_image,
                        cv2.COLOR_RGB2BGR
                    )

                    if not cv2.imwrite(str(out_path), bgr):
                        raise RuntimeError(
                            "Gagal menyimpan gambar."
                        )

                    status = result.get(
                        "status",
                        "success"
                    )

                    log_rows.append({
                        "split": split,
                        "class": cls,
                        "file": str(image_path),
                        "status": status,
                        "result": "success",
                    })

                    # Ekstraksi fitur untuk analisis
                    features = extract_features(
                        processed_image
                    )

                    feature_rows.append({
                        "split": split,
                        "class": cls,
                        "file": str(image_path),
                        **features,
                    })

                    # Visualisasi satu contoh per kelas training
                    if split == "train" and not visual_created:

                        fig, axes = plt.subplots(
                            1, 4, figsize=(14, 4)
                        )

                        keys = [
                            "original",
                            "face",
                            "enhanced",
                            "processed",
                        ]

                        titles = [
                            "Original",
                            "Face / Crop",
                            "CLAHE",
                            "224x224",
                        ]

                        for ax, key, title in zip(
                            axes,
                            keys,
                            titles
                        ):

                            ax.imshow(result[key])
                            ax.set_title(title)
                            ax.axis("off")

                        fig.tight_layout()

                        fig.savefig(
                            visual_dir / f"preprocessing_{cls}.png",
                            dpi=140
                        )

                        plt.close(fig)

                        make_feature_visuals(
                            processed_image,
                            visual_dir / f"features_{cls}"
                        )

                        visual_created = True

                except Exception as exc:

                    log_rows.append({
                        "split": split,
                        "class": cls,
                        "file": str(image_path),
                        "status": "error",
                        "result": str(exc),
                    })

                    with open(
                        review_file,
                        "a",
                        encoding="utf-8"
                    ) as f:

                        f.write(
                            f"{image_path} | {exc}\n"
                        )

    # Simpan log preprocessing
    log_path = OUTPUT_DIR / "preprocessing_log.csv"

    with open(
        log_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "class",
                "file",
                "status",
                "result",
            ]
        )

        writer.writeheader()
        writer.writerows(log_rows)

    # Simpan ekstraksi fitur
    feature_path = OUTPUT_DIR / "feature_analysis.csv"

    pd.DataFrame(feature_rows).to_csv(
        feature_path,
        index=False
    )

    # Ringkasan hasil
    df = pd.DataFrame(log_rows)

    success = (
        df["result"] == "success"
    ).sum() if not df.empty else 0

    failed = len(df) - success

    print("\nPREPROCESSING SELESAI")
    print("=" * 40)

    print("Jumlah kelas:", len(CLASS_NAMES))
    print("Kelas:", CLASS_NAMES)
    print("Total gambar:", len(log_rows))
    print("Berhasil:", success)
    print("Gagal:", failed)

    if not df.empty:

        successful_df = df[
            df["result"] == "success"
        ]

        print("\nDistribusi hasil berdasarkan split dan kelas:")
        print(
            successful_df.groupby(
                ["split", "class"]
            ).size()
        )

        print("\nDistribusi status preprocessing:")
        print(
            successful_df.groupby(
                ["split", "status"]
            ).size()
        )

    print("\nFile hasil:")
    print("Log:", log_path)
    print("Review:", review_file)
    print("Fitur:", feature_path)
    print("Visualisasi:", visual_dir)
    print("Dataset processed:", DATASET_PROCESSED_DIR)


if __name__ == "__main__":
    main()
