import os
from pathlib import Path

from dotenv import load_dotenv

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Load environment variables from project root
load_dotenv(PROJECT_ROOT / ".env", override=True)

# Database configuration
DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL is missing. Check your project's .env file."
    )

# Audio storage directory
UPLOAD_DIR = PROJECT_ROOT / "storage" / "uploads" / "audio"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Image storage directories
IMAGE_UPLOAD_DIR = PROJECT_ROOT / "storage" / "uploads" / "image"
IMAGE_STORAGE_DIR = PROJECT_ROOT / "storage" / "image"
IMAGE_EMBEDDINGS_DIR = IMAGE_STORAGE_DIR / "embeddings"
IMAGE_EXPERT_EMBEDDINGS_DIR = IMAGE_STORAGE_DIR / "expert_embeddings"
IMAGE_ANNOTATED_DIR = IMAGE_STORAGE_DIR / "annotated"

for _directory in (
    IMAGE_UPLOAD_DIR,
    IMAGE_STORAGE_DIR,
    IMAGE_EMBEDDINGS_DIR,
    IMAGE_EXPERT_EMBEDDINGS_DIR,
    IMAGE_ANNOTATED_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)