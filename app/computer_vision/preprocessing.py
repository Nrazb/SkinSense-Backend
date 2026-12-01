
import cv2
import numpy as np

from app.config import IMAGE_SIZE


class FacePreprocessor:

    def __init__(self):
        cascade_path = (
            cv2.data.haarcascades
            + "haarcascade_frontalface_default.xml"
        )

        self.detector = cv2.CascadeClassifier(cascade_path)

        if self.detector.empty():
            raise RuntimeError("Haar Cascade gagal dimuat.")

    def resize_with_padding(self, image):
        """
        Resize gambar ke IMAGE_SIZE tanpa mengubah rasio.
        Area kosong diisi dengan replikasi pixel tepi.
        """

        target_width, target_height = IMAGE_SIZE

        height, width = image.shape[:2]

        scale = min(
            target_width / width,
            target_height / height
        )

        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))

        resized = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

        pad_width = target_width - new_width
        pad_height = target_height - new_height

        top = pad_height // 2
        bottom = pad_height - top
        left = pad_width // 2
        right = pad_width - left

        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_REPLICATE
        )

        return padded

    def process(self, image_path):

        # 1. Membaca gambar
        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Gambar tidak bisa dibaca: {image_path}"
            )

        height, width = image.shape[:2]

        if height < 50 or width < 50:
            raise ValueError(
                "Ukuran gambar terlalu kecil."
            )

        original = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # 2. Deteksi wajah (opsional)
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )

        if len(faces) > 0:

            # Ambil wajah dengan area terbesar
            x, y, w, h = max(
                faces,
                key=lambda box: box[2] * box[3]
            )

            # Tambahkan margin
            mx = int(w * 0.12)
            my = int(h * 0.12)

            x1 = max(0, x - mx)
            y1 = max(0, y - my)
            x2 = min(width, x + w + mx)
            y2 = min(height, y + h + my)

            selected_image = image[y1:y2, x1:x2]

            status = "face_detected"

        else:

            # Face crop dan close-up tetap diterima
            selected_image = image.copy()

            status = "fallback_assumed_pre_cropped"

        if selected_image.size == 0:
            raise ValueError(
                "Area gambar tidak valid."
            )

        # 3. CLAHE
        lab = cv2.cvtColor(
            selected_image,
            cv2.COLOR_BGR2LAB
        )

        l_channel, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        enhanced_l = clahe.apply(l_channel)

        enhanced_lab = cv2.merge(
            (enhanced_l, a_channel, b_channel)
        )

        enhanced_bgr = cv2.cvtColor(
            enhanced_lab,
            cv2.COLOR_LAB2BGR
        )

        # 4. Resize dengan mempertahankan rasio
        resized = self.resize_with_padding(
            enhanced_bgr
        )

        processed_rgb = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2RGB
        )

        # 5. Hasil preprocessing
        return {
            "original": original,
            "face": cv2.cvtColor(
                selected_image,
                cv2.COLOR_BGR2RGB
            ),
            "enhanced": cv2.cvtColor(
                enhanced_bgr,
                cv2.COLOR_BGR2RGB
            ),
            "processed": processed_rgb,
            "status": status
        }
