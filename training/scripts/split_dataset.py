
from pathlib import Path
import shutil

from sklearn.model_selection import train_test_split

from app.config import CLASS_NAMES

BASE_DIR = Path(__file__).resolve().parents[2]

SOURCE_DIR = BASE_DIR / "dataset" / "cleaned"
OUTPUT_DIR = BASE_DIR / "dataset" / "split"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

RANDOM_STATE = 42


def split_dataset():
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Dataset cleaned tidak ditemukan: {SOURCE_DIR}"
        )

    # Hapus hasil split lama agar tidak ada data tertinggal.
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    total_images = 0

    for class_name in CLASS_NAMES:
        class_dir = SOURCE_DIR / class_name

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Folder kelas tidak ditemukan: {class_dir}"
            )

        images = [
            path for path in class_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        if len(images) < 3:
            raise ValueError(
                f"Data kelas {class_name} terlalu sedikit."
            )

        # 80% training, 20% sementara.
        train_images, temp_images = train_test_split(
            images,
            test_size=0.20,
            random_state=RANDOM_STATE,
            shuffle=True
        )

        # 10% validation dan 10% test.
        val_images, test_images = train_test_split(
            temp_images,
            test_size=0.50,
            random_state=RANDOM_STATE,
            shuffle=True
        )

        results = {
            "train": train_images,
            "validation": val_images,
            "test": test_images
        }

        print(f"\nKelas: {class_name}")

        for split_name, split_images in results.items():
            target_dir = OUTPUT_DIR / split_name / class_name
            target_dir.mkdir(parents=True, exist_ok=True)

            for index, image in enumerate(split_images):
                new_name = (
                    f"{class_name}_{index:05d}"
                    f"{image.suffix.lower()}"
                )

                shutil.copy2(
                    image,
                    target_dir / new_name
                )

            print(
                f"{split_name}: {len(split_images)} gambar"
            )

        total_images += len(images)

    print("PEMBAGIAN DATASET SELESAI")
    print("================================")
    print("Total gambar:", total_images)
    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    split_dataset()
