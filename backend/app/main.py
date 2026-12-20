"""FastAPI backend for Detect Emotion.

Run from backend/:  .venv/bin/uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import io
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from .inference import EmotionModel, FaceDetector

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(os.getenv("MODELS_DIR", PROJECT_ROOT / "models_v6"))
EXTRA_MODELS_DIR = Path(os.getenv("EXTRA_MODELS_DIR", PROJECT_ROOT / "web-app" / "models"))
YUNET_PATH = Path(os.getenv("YUNET_PATH", EXTRA_MODELS_DIR / "face_detection_yunet_2023mar.onnx"))
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "emotiefflib")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

MODELS: dict[str, EmotionModel] = {
    m.key: m
    for m in [
        EmotionModel(
            key="v6",
            name="V6 ConvNeXt ensemble",
            onnx_path=MODELS_DIR / "emotion_model.onnx",
            labels_path=MODELS_DIR / "labels.json",
            description="Trained in the notebook: 3 ConvNeXt models, grayscale 112x112.",
        ),
        EmotionModel(
            key="emotiefflib",
            name="EmotiEffLib enet_b2_7",
            onnx_path=EXTRA_MODELS_DIR / "emotiefflib" / "enet_b2_7.onnx",
            labels_path=EXTRA_MODELS_DIR / "emotiefflib" / "labels.json",
            description="Pretrained on AffectNet (Apache-2.0), colour 260x260.",
        ),
    ]
}

detector = FaceDetector(YUNET_PATH) if YUNET_PATH.is_file() else None

@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load the default model at startup so the first request is not slow.
    m = MODELS.get(DEFAULT_MODEL)
    if m and m.available and os.getenv("PRELOAD", "1") == "1":
        await run_in_threadpool(m.session)
    yield


app = FastAPI(title="Detect Emotion API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in CORS_ORIGINS if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok", "face_detector": detector is not None}


@app.get("/api/models")
def list_models():
    out = []
    for m in MODELS.values():
        info = {
            "key": m.key,
            "name": m.name,
            "description": m.description,
            "available": m.available,
            "loaded": m.loaded,
            "default": m.key == DEFAULT_MODEL,
        }
        if m.available:
            cfg = m.config
            info["classes"] = m.classes
            info["img_size"] = cfg.get("img_size")
            info["grayscale"] = cfg.get("grayscale")
            for k in ("test_acc", "test_macro_f1", "wild_test_acc"):
                if k in cfg:
                    info[k] = cfg[k]
        out.append(info)
    return {"models": out}


def _run(model: EmotionModel, im: Image.Image) -> dict:
    t0 = time.perf_counter()
    faces = detector.detect(im) if detector else []
    box = faces[0] if faces else None
    probs = model.predict(im, box)
    ranked = sorted(
        ({"label": c, "probability": p} for c, p in zip(model.classes, probs)),
        key=lambda d: d["probability"],
        reverse=True,
    )
    return {
        "model": model.key,
        "image": {"width": im.width, "height": im.height},
        "face": box.__dict__ if box else None,
        "faces_found": len(faces),
        "top": ranked[0],
        "predictions": ranked,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), model: str = Form(DEFAULT_MODEL)):
    m = MODELS.get(model)
    if m is None:
        raise HTTPException(400, f"Unknown model '{model}'. Choose one of: {', '.join(MODELS)}")
    if not m.available:
        raise HTTPException(503, f"Model files for '{model}' are missing on the server.")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Image is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "The file is not a readable image.")

    return await run_in_threadpool(_run, m, im)


# Serve the built React app (frontend/dist) when present, so one process can host everything.
if FRONTEND_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = FRONTEND_DIST / path
        if path and f.is_file() and FRONTEND_DIST in f.resolve().parents:
            return FileResponse(f)
        return FileResponse(FRONTEND_DIST / "index.html")
