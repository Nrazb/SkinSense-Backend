
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from app.config import (
    OUTPUT_DIR,
    CLASS_NAMES,
    SUPPORTED_EXTENSIONS
)

# Dataset hasil pembagian otomatis
BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_SPLIT_DIR = BASE_DIR / "dataset" / "split"


def main():
    rows = []

    for split in ["train", "validation", "test"]:
        for cls in CLASS_NAMES:
            folder = DATASET_SPLIT_DIR / split / cls

            count = (
                sum(
                    1 for p in folder.rglob("*")
                    if p.is_file()
                    and p.suffix.lower() in SUPPORTED_EXTENSIONS
                )
                if folder.exists()
                else 0
            )

            rows.append({
                "split": split,
                "class": cls,
                "image_count": count
            })

    df = pd.DataFrame(rows)

    # Simpan ringkasan
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        OUTPUT_DIR / "dataset_summary.csv",
        index=False
    )

    print("\n=== DISTRIBUSI DATASET SKINSENSE ===")
    print(df.to_string(index=False))

    # Peringatan folder kosong
    if (df["image_count"] == 0).any():
        print(
            "\nPERINGATAN: Ada folder kelas kosong "
            "atau tidak ditemukan. Periksa struktur dataset."
        )

    # Total setiap split
    print("\n=== TOTAL DATA PER SPLIT ===")
    print(df.groupby("split")["image_count"].sum())

    # Visualisasi
    pivot = df.pivot(
        index="class",
        columns="split",
        values="image_count"
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(10, 5)
    )

    ax.set_title("Distribusi Dataset SkinSense")
    ax.set_xlabel("Kelas")
    ax.set_ylabel("Jumlah Gambar")
    ax.legend(title="Split")

    plt.xticks(rotation=0)
    plt.tight_layout()

    visualization_dir = OUTPUT_DIR / "visualizations"
    visualization_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.savefig(
        visualization_dir / "dataset_distribution.png",
        dpi=150
    )

    plt.close()

    print(
        "\nRingkasan tersimpan:",
        OUTPUT_DIR / "dataset_summary.csv"
    )

    print(
        "Visualisasi tersimpan:",
        visualization_dir / "dataset_distribution.png"
    )

if __name__ == "__main__":
    main()