from fastapi import APIRouter, UploadFile, File, HTTPException
from pathlib import Path
import tempfile
import os

from app.computer_vision.prediction import SkinPredictor

router = APIRouter(
    prefix="/api/predictions",
    tags=["Skin Detection"]
)

# Model dimuat satu kali ketika aplikasi dijalankan
predictor = SkinPredictor()

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}

MAX_FILE_SIZE = 10 * 1024 * 1024


@router.post("/detect")
async def detect_skin(file: UploadFile = File(...)):

    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Format gambar tidak didukung."
        )

    temp_path = None

    try:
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
            temp_path = temp_file.name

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