from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException,
    Form
)
from pathlib import Path
import tempfile
import os

from app.computer_vision.prediction import SkinPredictor
from app.recommendation.service import RecommendationService


router = APIRouter(
    prefix="/api/predictions",
    tags=["Skin Detection"]
)

# Model CNN dimuat satu kali.
predictor = SkinPredictor()

# RecommendationService dibuat saat pertama kali dibutuhkan.
recommendation_service = None

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}

MAX_FILE_SIZE = 10 * 1024 * 1024


def get_recommendation_service():
    global recommendation_service

    if recommendation_service is None:
        recommendation_service = RecommendationService()

    return recommendation_service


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


# ==========================================
# ENDPOINT 1: DETEKSI JENIS KULIT SAJA


@router.post("/detect")
async def detect_skin(file: UploadFile = File(...)):
    temp_path = None

    try:
        temp_path = await save_temp_image(file)

        result = predictor.predict(temp_path)

        return {
            "success": True,
            "message": "Deteksi jenis kulit berhasil.",
            "data": result
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Gagal melakukan deteksi: {str(e)}"
        )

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

        # 2. Jalankan klasifikasi CNN.
        classification = predictor.predict(temp_path)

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
        service = get_recommendation_service()

        # 6. Rekomendasi produk.
        products = service.recommend_products(
            skin_probabilities=fuzzy_probabilities,
            sensitivity=sensitivity,
            allergies=allergy_list,
            avoided_ingredients=avoided_list,
            categories=category_list,
            top_n=top_n
        )

        # 7. Rekomendasi perawatan.
        treatments = service.recommend_treatments(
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

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Gagal melakukan deteksi dan rekomendasi: {str(e)}"
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()
