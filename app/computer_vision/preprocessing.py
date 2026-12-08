import cv2
import numpy as np

from app.config import IMAGE_SIZE

ENABLE_FACE_CROP = False
MIN_SKIN_RATIO = 0.25


class InvalidImageError(ValueError):
    """Gambar ditolak karena masalah input (rusak, terlalu kecil, bukan kulit)."""


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def create_face_detector():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError("Haar Cascade gagal dimuat.")
    return detector


def detect_faces(gray_image, detector):
    return detector.detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50),
    )


def compute_skin_ratio(bgr_image):
    ycrcb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)

    mask_ycrcb = cv2.inRange(
        ycrcb,
        np.array([0, 133, 77], dtype=np.uint8),
        np.array([255, 173, 127], dtype=np.uint8),
    )
    mask_hsv = cv2.inRange(
        hsv,
        np.array([0, 15, 40], dtype=np.uint8),
        np.array([25, 255, 255], dtype=np.uint8),
    )
    skin_mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)
    return float(np.mean(skin_mask > 0))


class FacePreprocessor:

    def __init__(self):
        self.detector = create_face_detector()

    def resize_with_padding(self, image):
        target_width, target_height = IMAGE_SIZE
        height, width = image.shape[:2]

        scale = min(target_width / width, target_height / height)
        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))

        resized = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA,
        )

        pad_width = target_width - new_width
        pad_height = target_height - new_height

        top = pad_height // 2
        bottom = pad_height - top
        left = pad_width // 2
        right = pad_width - left

        return cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_REPLICATE,
        )

    def process(self, image_path):
        image = read_image(image_path)
        if image is None:
            raise InvalidImageError("Gambar tidak bisa dibaca atau file rusak.")
        return self.process_image(image)

    def process_image(self, image):
        height, width = image.shape[:2]
        if height < 50 or width < 50:
            raise InvalidImageError("Ukuran gambar terlalu kecil.")

        original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray, self.detector)
        has_face = len(faces) > 0
        skin_ratio = compute_skin_ratio(image)

        if not has_face and skin_ratio < MIN_SKIN_RATIO:
            raise InvalidImageError(
                f"Bukan wajah close-up / rasio kulit terlalu rendah ({skin_ratio:.2f})."
            )

        # Tidak melakukan crop tambahan agar area close-up/wajah tetap utuh.
        if ENABLE_FACE_CROP and has_face:
            x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
            mx = int(w * 0.12)
            my = int(h * 0.12)
            x1 = max(0, x - mx)
            y1 = max(0, y - my)
            x2 = min(width, x + w + mx)
            y2 = min(height, y + h + my)
            selected_image = image[y1:y2, x1:x2]
            status = "face_cropped"
        else:
            selected_image = image.copy()
            status = "face_detected_no_crop" if has_face else "closeup_no_crop"

        if selected_image.size == 0:
            raise InvalidImageError("Area gambar tidak valid.")

        lab = cv2.cvtColor(selected_image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l_channel)
        enhanced_bgr = cv2.cvtColor(
            cv2.merge((enhanced_l, a_channel, b_channel)),
            cv2.COLOR_LAB2BGR,
        )

        resized = self.resize_with_padding(enhanced_bgr)
        processed_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        return {
            "original": original,
            "face": cv2.cvtColor(selected_image, cv2.COLOR_BGR2RGB),
            "enhanced": cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB),
            "processed": processed_rgb,
            "status": status,
        }