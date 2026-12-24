import os
from backend.app.api.reports import router as reports_router
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Preserve CUDA visibility for the PyTorch/SPARROW image pipeline.
# Importing audio_router loads TensorFlow with CUDA_VISIBLE_DEVICES="-1",
# locking TensorFlow itself to CPU so Perch v2 stays CPU-only.
_prev_cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
from backend.app.api.audio import router as audio_router  # noqa: E402

if _prev_cuda_visible_devices is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _prev_cuda_visible_devices

# Explicitly hide GPUs from TensorFlow's runtime before lazy Perch v2 loading
# so Perch stays CPU-only while PyTorch and SPARROW use cuda:0.
try:
    import tensorflow as _tf

    _tf.config.set_visible_devices([], "GPU")
except Exception:
    pass

from backend.app.api.image import router as image_router  # noqa: E402
from backend.app.api.platform import router as platform_router  # noqa: E402
from backend.app.services.image_analysis import get_image_analysis_service  # noqa: E402

app = FastAPI(
    title="ForestKnight API",
    description="Multimodal audio and image biodiversity discovery platform",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(audio_router)
app.include_router(image_router)
app.include_router(platform_router)
app.include_router(reports_router)

@app.get("/")
def root():
    return {
        "project": "ForestKnight",
        "status": "online",
        "version": "1.0.0",
    }


@app.get("/health")
def health():
    image_service = get_image_analysis_service()
    return {
        "status": "healthy",
        "backend": "online",
        "ai_engine": "ready" if image_service.is_initialized else "lazy_not_initialized",
        "image_ai_initialized": image_service.is_initialized,
    }
