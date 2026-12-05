from fastapi import FastAPI

from app.routes.prediction_routes import router as prediction_router

app = FastAPI(
    title="SkinSense API",
    description="API klasifikasi jenis kulit wajah menggunakan MobileNetV2 dan rekomendasi perawatan dan produk skincare",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "success": True,
        "message": "SkinSense API is running"
    }


app.include_router(prediction_router)