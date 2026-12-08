import logging
import os
import tempfile
import threading
from pathlib import Path

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException,
    Form
)
from fastapi.concurrency import run_in_threadpool

from app.computer_vision.prediction import SkinPredictor
from app.computer_vision.preprocessing import InvalidImageError
from app.recommendation.service import RecommendationService

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/predictions",
    tags=["Skin Detection"]
)

# Model CNN dan RecommendationService dimuat saat pertama kali dibutuhkan.
_predictor = None
_recommendation_service = None
_load_lock = threading.Lock()

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}

MAX_FILE_SIZE = 10 * 1024 * 1024

SERVER_ERROR_DETAIL = "Terjadi kesalahan pada server saat memproses gambar."


def get_predictor():
    global _predictor

    if _predictor is None:
        with _load_lock:
            if _predictor is None:
                _predictor = SkinPredictor()

    return _predictor


def get_recommendation_service():
    global _recommendation_service

    if _recommendation_service is None:
        with _load_lock:
            if _recommendation_service is None:
                _recommendation_service = RecommendationService()

    return _recommendation_service


async def load_predictor():
    try:
        return await run_in_threadpool(get_predictor)
    except FileNotFoundError:
        logger.exception("Model klasifikasi tidak ditemukan.")
        raise HTTPException(
            status_code=503,
            detail="Model klasifikasi belum tersedia."
        )


def parse_list(value: str) -> list[str]:
    return [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]


async def save_temp_image(file: UploadFile):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Format gambar tidak didukung."
        )

    contents = await file.read(MAX_FILE_SIZE + 1)

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="File gambar kosong."
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Ukuran gambar maksimal 10 MB."
        )

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=extension
    ) as temp_file:
        temp_file.write(contents)
        return temp_file.name


def normalize_probabilities(probabilities: dict) -> dict:
    """
    Mengubah probabilitas dari persentase (0-100)
    menjadi desimal (0-1) untuk input Fuzzy Sugeno.
    """
    return {
        name: float(value) / 100
        for name, value in probabilities.items()
    }


# ENDPOINT 1: DETEKSI JENIS KULIT
@router.post("/detect")
async def detect_skin(file: UploadFile = File(...)):
    temp_path = None

    try:
        temp_path = await save_temp_image(file)
        predictor = await load_predictor()

        result = await run_in_threadpool(predictor.predict, temp_path)

        return {
            "success": True,
            "message": "Deteksi jenis kulit berhasil.",
            "data": result
        }

    except HTTPException:
        raise

    except InvalidImageError as e:
        # Kesalahan input (bukan wajah/kulit, gambar rusak, terlalu kecil).
        raise HTTPException(status_code=422, detail=str(e))

    except Exception:
        logger.exception("Gagal melakukan deteksi.")
        raise HTTPException(status_code=500, detail=SERVER_ERROR_DETAIL)

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()


# ENDPOINT 2: DETEKSI + REKOMENDASI
@router.post("/detect-and-recommend")
async def detect_and_recommend(
    file: UploadFile = File(...),
    sensitivity: float = Form(50, ge=0, le=100),
    allergies: str = Form(""),
    avoided_ingredients: str = Form(""),
    categories: str = Form(""),
    top_n: int = Form(10, ge=1, le=100)
):
    temp_path = None

    try:
        # 1. Simpan foto sementara.
        temp_path = await save_temp_image(file)

        # 2. Jalankan klasifikasi CNN (di thread terpisah).
        predictor = await load_predictor()
        classification = await run_in_threadpool(predictor.predict, temp_path)

        # Probabilitas asli dalam persentase.
        probabilities = classification["probabilities"]

        # Validasi kelas hasil CNN.
        required_classes = {"dry", "normal", "oily"}

        if set(probabilities.keys()) != required_classes:
            raise ValueError(
                "Kelas prediksi harus dry, normal, dan oily."
            )

        # 3. Ubah probabilitas menjadi desimal.
        fuzzy_probabilities = normalize_probabilities(
            probabilities
        )

        # 4. Siapkan preferensi pengguna.
        allergy_list = parse_list(allergies)
        avoided_list = parse_list(avoided_ingredients)
        category_list = parse_list(categories)

        # 5. Ambil recommendation service.
        service = await run_in_threadpool(get_recommendation_service)

        # 6. Rekomendasi produk.
        products = await run_in_threadpool(
            service.recommend_products,
            skin_probabilities=fuzzy_probabilities,
            sensitivity=sensitivity,
            allergies=allergy_list,
            avoided_ingredients=avoided_list,
            categories=category_list,
            top_n=top_n
        )

        # 7. Rekomendasi perawatan.
        treatments = await run_in_threadpool(
            service.recommend_treatments,
            skin_probabilities=fuzzy_probabilities,
            sensitivity=sensitivity,
            top_n=top_n
        )

        # 8. Kembalikan hasil.
        return {
            "success": True,
            "message": "Deteksi dan rekomendasi berhasil.",
            "data": {
                "classification": classification,

                "preferences": {
                    "sensitivity": sensitivity,
                    "allergies": allergy_list,
                    "avoided_ingredients": avoided_list,
                    "categories": category_list
                },

                "recommendations": {
                    "products": products,
                    "treatments": treatments
                }
            }
        }

    except HTTPException:
        raise

    except InvalidImageError as e:
        raise HTTPException(status_code=422, detail=str(e))

    except Exception:
        logger.exception("Gagal melakukan deteksi dan rekomendasi.")
        raise HTTPException(status_code=500, detail=SERVER_ERROR_DETAIL)

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()