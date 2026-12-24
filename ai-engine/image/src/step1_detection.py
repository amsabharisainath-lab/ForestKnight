"""Image loading, duplicate filtering and MegaDetector V6 via SPARROW Engine."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import sparrow_engine
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

MD_CLASS_NAMES = {
    0: "animal",
    1: "person",
    2: "vehicle",
}

BOX_COLORS = {
    0: (34, 197, 94),
    1: (249, 115, 22),
    2: (239, 68, 68),
}


@dataclass
class DetectionBox:
    """Single MegaDetector bounding box."""

    xyxy: Tuple[int, int, int, int]
    class_id: int
    class_name: str
    confidence: float


@dataclass
class LoadedImageBatch:
    """Result of loading and filtering image paths."""

    valid_paths: List[Path]
    skipped_broken: List[Tuple[Path, str]]
    skipped_duplicates: List[Tuple[Path, Path]]


def _sha256_file(path: Path, chunk_size: int = 65536) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def load_and_filter_images(paths_or_dir: Path | Iterable[Path]) -> LoadedImageBatch:
    """Skip broken images and exact SHA-256 duplicates."""

    if isinstance(paths_or_dir, (str, Path)):
        root = Path(paths_or_dir)
        candidates = sorted(
            p for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    else:
        candidates = [Path(p) for p in paths_or_dir]

    valid_paths = []
    skipped_broken = []
    skipped_duplicates = []
    seen_hashes = {}

    for path in candidates:
        if not path.exists():
            skipped_broken.append((path, "File does not exist"))
            continue

        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                img.load()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            skipped_broken.append((path, f"Broken or unreadable image: {exc}"))
            continue

        file_hash = _sha256_file(path)

        if file_hash in seen_hashes:
            skipped_duplicates.append((path, seen_hashes[file_hash]))
            continue

        seen_hashes[file_hash] = path
        valid_paths.append(path)

    return LoadedImageBatch(
        valid_paths=valid_paths,
        skipped_broken=skipped_broken,
        skipped_duplicates=skipped_duplicates,
    )


def draw_detections(image: Image.Image, boxes: List[DetectionBox]) -> Image.Image:
    """Draw color-coded bounding boxes."""

    annotated = ImageOps.exif_transpose(image).convert("RGB")
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()

    for box in boxes:
        x1, y1, x2, y2 = box.xyxy
        color = BOX_COLORS.get(box.class_id, (59, 130, 246))

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        label = f"{box.class_name} {box.confidence:.2f}"
        text_bbox = draw.textbbox((x1, y1), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        label_y1 = max(0, y1 - text_h - 6)

        draw.rectangle(
            [x1, label_y1, x1 + text_w + 8, label_y1 + text_h + 6],
            fill=color,
        )
        draw.text(
            (x1 + 4, label_y1 + 3),
            label,
            fill=(255, 255, 255),
            font=font,
        )

    return annotated


class MegaDetectorRunner:
    """MegaDetector V6 inference through SPARROW Engine."""

    def __init__(
        self,
        version: str = "MDV6-yolov10-e",
        device: Optional[str] = None,
        conf_threshold: float = 0.25,
    ) -> None:
        self.version = version
        self.device = device or "auto"
        self.conf_threshold = conf_threshold

        project_root = Path(__file__).resolve().parents[3]
        self.model_dir = Path(
            os.getenv(
                "SPARROW_ENGINE_MODEL_DIR",
                str(project_root / "storage" / "models" / "image"),
            )
        )

        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"SPARROW model directory not found: {self.model_dir}"
            )

        sparrow_engine.init(
            device=self.device,
            model_dir=str(self.model_dir),
        )

        installed = {model.id for model in sparrow_engine.list_models()}
        if self.version not in installed:
            raise RuntimeError(
                f"Model {self.version} is not installed. "
                f"Available models: {sorted(installed)}"
            )

        print(
            f"SPARROW initialized: device={sparrow_engine.active_device()}, "
            f"model={self.version}"
        )

    def detect_image(self, image_path: Path) -> dict:
        """Run MegaDetector on one image."""

        image_path = Path(image_path)

        results = sparrow_engine.detect(
            str(image_path),
            model=self.version,
            threshold=self.conf_threshold,
        )

        if not results:
            raise RuntimeError(
                f"SPARROW returned no result for image: {image_path}"
            )

        result = results[0]
        width, height = result.image_size

        boxes: List[DetectionBox] = []

        for detection in result.detections:
            class_id = int(detection.label_id)
            class_name = MD_CLASS_NAMES.get(
                class_id,
                str(detection.label).lower(),
            )

            x1, y1, x2, y2 = detection.bbox.to_pixels(width, height)

            boxes.append(
                DetectionBox(
                    xyxy=(int(x1), int(y1), int(x2), int(y2)),
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(detection.confidence),
                )
            )

        animal_count = sum(1 for box in boxes if box.class_id == 0)
        person_vehicle_count = sum(
            1 for box in boxes if box.class_id in (1, 2)
        )

        with Image.open(image_path) as img:
            annotated = draw_detections(img, boxes)

        return {
            "file": str(image_path),
            "animal_count": animal_count,
            "person_vehicle_count": person_vehicle_count,
            "count_message": f"at least {animal_count} detected",
            "boxes": boxes,
            "annotated_image": annotated,
        }
