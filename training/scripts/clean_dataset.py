
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

import imagehash
import pandas as pd
import shutil

BASE_DIR = Path(__file__).resolve().parents[2]

SOURCE_DIR = BASE_DIR / "dataset" / "raw"
CLEAN_DIR = BASE_DIR / "dataset" / "cleaned"

CLASS_NAMES = ["dry", "normal", "oily"]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

MIN_WIDTH = 100
MIN_HEIGHT = 100
HASH_THRESHOLD = 4

records = []
seen_hashes = []


def inspect_image(image_path):
    try:
        with Image.open(image_path) as img:
            img.verify()

        with Image.open(image_path) as img:
            width, height = img.size

            if width < MIN_WIDTH or height < MIN_HEIGHT:
                return None, "Ukuran gambar terlalu kecil"

            phash = imagehash.phash(img.convert("RGB"))

        return phash, "Valid"

    except (UnidentifiedImageError, OSError, ValueError):
        return None, "File rusak atau tidak valid"


def find_duplicate(phash):
    for old_hash, old_class in seen_hashes:
        distance = phash - old_hash

        if distance <= HASH_THRESHOLD:
            return old_class, distance

    return None, None


def clean_dataset():
    # Bersihkan hasil cleaning sebelumnya agar tidak ada
    # gambar lama yang masih tertinggal.
    if CLEAN_DIR.exists():
        shutil.rmtree(CLEAN_DIR)

    for class_name in CLASS_NAMES:
        source_class = SOURCE_DIR / class_name

        if not source_class.exists():
            raise FileNotFoundError(
                f"Folder tidak ditemukan: {source_class}"
            )

        (CLEAN_DIR / class_name).mkdir(
            parents=True,
            exist_ok=True
        )

    # Duplikasi diperiksa lintas kelas juga
    image_paths = []

    for class_name in CLASS_NAMES:
        class_dir = SOURCE_DIR / class_name

        for path in class_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                image_paths.append((path, class_name))

    for image_path, class_name in tqdm(
        image_paths,
        desc="Cleaning dataset"
    ):
        phash, reason = inspect_image(image_path)
        status = "rejected"

        if phash is not None:
            duplicate_class, distance = find_duplicate(phash)

            if duplicate_class is None:
                seen_hashes.append((phash, class_name))

                destination = (
                    CLEAN_DIR / class_name / image_path.name
                )

                shutil.copy2(image_path, destination)
                status = "clean"
                reason = "Valid dan tidak terdeteksi duplikat"

            elif duplicate_class != class_name:
                reason = (
                    f"Duplikat lintas kelas: {duplicate_class}"
                )
            else:
                reason = "Duplikat dalam kelas yang sama"

        records.append({
            "filename": image_path.name,
            "source": str(image_path),
            "class": class_name,
            "status": status,
            "reason": reason
        })

    # Simpan laporan
    report_dir = BASE_DIR / "training" / "outputs"
    report_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(records)
    df.to_csv(
        report_dir / "cleaning_report.csv",
        index=False
    )

    print("\n=== HASIL CLEANING ===")
    print(df.groupby(["class", "status"]).size())

    print("\nTotal gambar:", len(df))
    print("Berhasil dibersihkan:", (df["status"] == "clean").sum())
    print("Tidak digunakan:", (df["status"] == "rejected").sum())

    print("\nDataset bersih:", CLEAN_DIR)


if __name__ == "__main__":
    clean_dataset()
