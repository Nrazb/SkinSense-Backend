import hashlib
from collections import defaultdict
from pathlib import Path
import shutil

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from app.config import CLASS_NAMES, SUPPORTED_EXTENSIONS
from app.computer_vision.preprocessing import (
    create_face_detector,
    detect_faces,
    read_image,
)

BASE_DIR = Path(__file__).resolve().parents[2]
SOURCE_DIR = BASE_DIR / "dataset" / "raw"
CLEAN_DIR = BASE_DIR / "dataset" / "cleaned"

MIN_SIDE = 256
MIN_BRIGHTNESS = 50.0
MAX_BRIGHTNESS = 230.0
MIN_BLUR_SCORE = 25.0


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def adjust_brightness_gentle(bgr_image, brightness):
    # Gamma dibuat sangat ringan supaya minyak (oily) dan rona kulit nya tidak bergeser
    if brightness < MIN_BRIGHTNESS:
        target = 85.0
        gamma = np.clip(
            np.log(target / 255.0) / np.log(max(brightness, 1.0) / 255.0),
            0.70,
            0.95,
        )
    elif brightness > MAX_BRIGHTNESS:
        target = 195.0
        gamma = np.clip(np.log(target / 255.0) / np.log(min(brightness, 254.0) / 255.0),1.05,1.40,)
    else:
        return bgr_image, None

    # Gamma sudah dihitung sebagai eksponen langsung,
    # sehingga gamma < 1 mencerahkan dan gamma > 1 menggelapkan.
    table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)],dtype=np.uint8,)
    return cv2.LUT(bgr_image, table), f"gamma({gamma:.2f})"

def upscale_if_small(bgr_image):
    h, w = bgr_image.shape[:2]
    min_dim = min(h, w)
    if min_dim >= MIN_SIDE:
        return bgr_image, None

    scale = MIN_SIDE / float(min_dim)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(bgr_image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return resized, f"upscale({w}x{h}->{new_w}x{new_h})"


def light_sharpen_if_blur(bgr_image):
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_score >= MIN_BLUR_SCORE:
        return bgr_image, blur_score, None

    # Bobot kecil agar tekstur pori dan kulit kering (dry) tidak over-sharpened.
    gaussian = cv2.GaussianBlur(bgr_image, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(bgr_image, 1.15, gaussian, -0.15, 0)

    sharp_gray = cv2.cvtColor(sharpened, cv2.COLOR_BGR2GRAY)
    blur_after = float(cv2.Laplacian(sharp_gray, cv2.CV_64F).var())
    return sharpened, blur_after, f"light_sharpen({blur_score:.1f}->{blur_after:.1f})"


def repair_image(image_path, detector):
    bgr = read_image(image_path)
    if bgr is None or bgr.size == 0:
        return False, "unreadable", "File rusak atau tidak bisa dibaca", None, {}

    actions = []
    h0, w0 = bgr.shape[:2]
    gray0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    brightness0 = float(np.mean(gray0))
    blur0 = float(cv2.Laplacian(gray0, cv2.CV_64F).var())
    faces = detect_faces(gray0, detector)

    img, act_upscale = upscale_if_small(bgr)
    if act_upscale:
        actions.append(act_upscale)

    gray_curr = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness_curr = float(np.mean(gray_curr))
    img, act_bright = adjust_brightness_gentle(img, brightness_curr)
    if act_bright:
        actions.append(act_bright)

    img, blur_after, act_sharp = light_sharpen_if_blur(img)
    if act_sharp:
        actions.append(act_sharp)

    gray_final = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness_final = float(np.mean(gray_final))
    h1, w1 = img.shape[:2]

    metrics = {
        "orig_size": f"{w0}x{h0}",
        "final_size": f"{w1}x{h1}",
        "brightness_before": round(brightness0, 2),
        "brightness_after": round(brightness_final, 2),
        "blur_before": round(blur0, 2),
        "blur_after": round(blur_after, 2),
        "face_detected": len(faces) > 0,
    }

    if actions:
        return True, "repaired", " + ".join(actions), img, metrics
    return True, "unchanged", "Sudah baik tanpa perbaikan", img, metrics


def collect_images():
    image_paths = []
    for class_name in CLASS_NAMES:
        class_dir = SOURCE_DIR / class_name
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                image_paths.append((path, class_name))
    return image_paths


def clean_dataset():
    # Validasi folder sumber dulu, sebelum menghapus hasil cleaning lama.
    for class_name in CLASS_NAMES:
        source_class = SOURCE_DIR / class_name
        if not source_class.exists():
            raise FileNotFoundError(f"Folder tidak ditemukan: {source_class}")

    detector = create_face_detector()
    records = []

    if CLEAN_DIR.exists():
        shutil.rmtree(CLEAN_DIR)
    for class_name in CLASS_NAMES:
        (CLEAN_DIR / class_name).mkdir(parents=True, exist_ok=True)

    image_paths = collect_images()

    # Pass 1: hitung hash semua file dan catat kelas tempat tiap hash muncul.
    digests = [file_md5(path) for path, _ in tqdm(image_paths, desc="Hashing")]
    classes_by_hash = defaultdict(set)
    for (_, class_name), digest in zip(image_paths, digests):
        classes_by_hash[digest].add(class_name)

    # Pass 2: buang konflik label, duplikat, lalu perbaiki gambar.
    seen_hash = set()
    for (image_path, class_name), digest in tqdm(
        list(zip(image_paths, digests)), desc="Cleaning dataset"
    ):
        conflict_classes = classes_by_hash[digest]
        if len(conflict_classes) > 1:
            # Label tidak bisa dipercaya, jadi semua salinan dibuang.
            records.append({
                "filename": image_path.name,
                "source": str(image_path),
                "class": class_name,
                "status": "label_conflict_removed",
                "reason": "Konflik label: file identik ada di kelas "
                          + ", ".join(sorted(conflict_classes)),
            })
            continue

        if digest in seen_hash:
            records.append({
                "filename": image_path.name,
                "source": str(image_path),
                "class": class_name,
                "status": "duplicate_skipped",
                "reason": "Duplikat file identik",
            })
            continue
        seen_hash.add(digest)

        ok, status, reason, out_img, metrics = repair_image(image_path, detector)

        if ok and out_img is not None:
            destination = CLEAN_DIR / class_name / image_path.name
            counter = 1
            while destination.exists():
                destination = CLEAN_DIR / class_name / f"{image_path.stem}_{counter}{image_path.suffix}"
                counter += 1

            if status == "unchanged":
                shutil.copy2(image_path, destination)
            else:
                ext = image_path.suffix.lower()
                if ext in [".jpg", ".jpeg"]:
                    cv2.imwrite(str(destination), out_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                else:
                    cv2.imwrite(str(destination), out_img)

        records.append({
            "filename": image_path.name,
            "source": str(image_path),
            "class": class_name,
            "status": status,
            "reason": reason,
            **metrics,
        })

    report_dir = BASE_DIR / "training" / "outputs"
    report_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(report_dir / "cleaning_report.csv", index=False)

    print("\n=== HASIL CLEANING ===")
    print(df.groupby(["class", "status"]).size())
    print("\nTotal file diproses:", len(df))
    print("Tidak berubah (salin asli):", (df["status"] == "unchanged").sum())
    print("Diperbaiki (repaired):", (df["status"] == "repaired").sum())
    print("Duplikat dilewati:", (df["status"] == "duplicate_skipped").sum())
    print("Konflik label dibuang:", (df["status"] == "label_conflict_removed").sum())
    print("File rusak/tidak terbaca:", (df["status"] == "unreadable").sum())


if __name__ == "__main__":
    clean_dataset()