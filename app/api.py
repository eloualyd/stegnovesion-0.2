from contextlib import asynccontextmanager
import io
import os
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.inference.predictor import StegoPredictor

CHECKPOINT_PATH = os.getenv("STEGO_CHECKPOINT", "outputs/image_cnn_baseline/best_model.pt")
DEVICE = os.getenv("STEGO_DEVICE", "auto")

predictor: StegoPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    predictor = StegoPredictor(checkpoint_path=CHECKPOINT_PATH, device=DEVICE)
    yield
    predictor = None


app = FastAPI(
    title="StegoVision-AI API",
    description="Spatial-domain image steganalysis using a 30-kernel SRM CNN.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _decode_lossless_image(raw_bytes: bytes, filename: str | None) -> Image.Image:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail=f"Empty file uploaded: {filename or unknown}")
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
        return img
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported or corrupted image ({filename or unknown}): {exc}",
        ) from exc


@app.get("/health")
def health():
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not initialized")
    return {
        "status": "ok",
        "checkpoint": CHECKPOINT_PATH,
        "device": str(predictor.device),
        "channels": predictor.channels,
        "patch_size": predictor.patch_size,
        "threshold": predictor.threshold,
        "default_aggregation": predictor.aggregation,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(..., description="Image file (PNG, BMP, TIFF recommended)"),
    agg: Literal["mean", "max"] = Query("mean", description="Patch probability aggregation mode"),
):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not initialized")

    raw = await file.read()
    img = _decode_lossless_image(raw, file.filename)
    width, height = img.size
    img_format = img.format

    verdict = predictor.predict_image(img, agg=agg)
    return {
        "filename": file.filename,
        "format": img_format,
        "width": width,
        "height": height,
        **verdict,
    }


@app.post("/predict/batch")
async def predict_batch(
    files: list[UploadFile] = File(..., description="Multiple image files to analyze"),
    agg: Literal["mean", "max"] = Query("mean", description="Patch probability aggregation mode"),
):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not initialized")

    results = []
    for upload in files:
        raw = await upload.read()
        img = _decode_lossless_image(raw, upload.filename)
        width, height = img.size
        img_format = img.format
        verdict = predictor.predict_image(img, agg=agg)
        results.append({
            "filename": upload.filename,
            "format": img_format,
            "width": width,
            "height": height,
            **verdict,
        })

    return {"count": len(results), "results": results}


app.mount("/", StaticFiles(directory="app/static", html=True), name="static")
