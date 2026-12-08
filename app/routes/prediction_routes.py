import logging
import math
import os
import tempfile
import threading
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from fastapi.concurrency import run_in_threadpool

from app.computer_vision.prediction import SkinPredictor
from app.computer_vision.preprocessing import InvalidImageError
from app.recommendation.service import RecommendationService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/predictions", tags=["Skin Detection & Recommendation"])

_predictor = None
_recommendation_service = None
_load_lock = threading.Lock()

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FILE_SIZE = 10 * 1024 * 1024
REQUIRED_CLASSES = {"dry", "normal", "oily"}
SERVER_ERROR_DETAIL = "Terjadi kesalahan pada server saat memproses permintaan."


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


async def save_temp_image(file: UploadFile) -> str:
    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Format gambar tidak didukung.")

    contents = await file.read(MAX_FILE_SIZE + 1)

    if not contents:
        raise HTTPException(status_code=400, detail="File gambar kosong.")

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="Ukuran gambar maksimal 10 MB.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as temp_file:
        temp_file.write(contents)
        return temp_file.name


def parse_form_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def validate_cnn_probabilities(probabilities_percent: dict) -> dict:
    if not isinstance(probabilities_percent, dict) or set(probabilities_percent) != REQUIRED_CLASSES:
        raise ValueError("Output CNN harus memiliki kelas dry, normal, dan oily.")

    probabilities = {}

    for key, value in probabilities_percent.items():
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"Probabilitas CNN untuk {key} tidak valid.")

        if not math.isfinite(value) or not 0 <= value <= 100:
            raise ValueError(f"Probabilitas CNN untuk {key} harus berada pada 0..100.")

        probabilities[key] = value / 100.0

    if not math.isclose(sum(probabilities.values()), 1.0, abs_tol=0.02):
        raise ValueError("Total probabilitas CNN tidak valid.")

    return probabilities


@router.post("/detect-and-recommend")
async def detect_and_recommend(
    file: UploadFile = File(...),
    sensitivity: float = Form(50, ge=0, le=100),
    allergies: str = Form(""),
    avoided_ingredients: str = Form(""),
    categories: str = Form(""),
    top_n: int = Form(10, ge=1, le=100),
):
    temp_path = None

    try:
        temp_path = await save_temp_image(file)

        try:
            predictor = await run_in_threadpool(get_predictor)
        except FileNotFoundError:
            logger.exception("Model CNN tidak ditemukan.")
            raise HTTPException(status_code=503, detail="Model klasifikasi belum tersedia.")

        classification = await run_in_threadpool(predictor.predict, temp_path)

        probabilities = validate_cnn_probabilities(
            classification.get("probabilities")
        )

        skin_type = classification.get("skin_type")

        if skin_type not in REQUIRED_CLASSES:
            raise ValueError("Jenis kulit hasil CNN tidak valid.")

        try:
            service = await run_in_threadpool(get_recommendation_service)
        except FileNotFoundError:
            logger.exception("Dataset rekomendasi belum tersedia.")
            raise HTTPException(
                status_code=503,
                detail="Dataset rekomendasi belum siap. Jalankan pipeline cleaning terlebih dahulu.",
            )

        result = await run_in_threadpool(
            service.recommend_all,
            skin_probabilities=probabilities,
            sensitivity=sensitivity,
            allergies=parse_form_list(allergies),
            avoided_ingredients=parse_form_list(avoided_ingredients),
            categories=parse_form_list(categories),
            top_n=top_n,
        )

        return {
            "skin_type": skin_type,
            "confidence": classification["confidence"],
            "products": result["products"],
            "treatments": result["treatments"],
        }

    except HTTPException:
        raise
    except InvalidImageError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except ValueError as exc:
        logger.warning("Input atau output pemrosesan tidak valid: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        logger.exception("Gagal menjalankan deteksi dan rekomendasi.")
        raise HTTPException(status_code=500, detail=SERVER_ERROR_DETAIL)
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                logger.warning("Gagal menghapus temporary file: %s", temp_path)

        await file.close()
