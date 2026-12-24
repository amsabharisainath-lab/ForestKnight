"""Step 1: Image loading, broken/duplicate filtering, MegaDetector V6 detection, and box drawing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
from PytorchWildlife.models import detection as pw_detection

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# MegaDetector class IDs: 0 = animal, 1 = person, 2 = vehicle
MD_CLASS_NAMES = {
    0: "animal",
    1: "person",
    2: "vehicle",
}

BOX_COLORS = {
    0: (34, 197, 94),   # green for animal
    1: (249, 115, 22),  # orange for person
    2: (239, 68, 68),   # red for vehicle
}


@dataclass
class DetectionBox:
    """Single bounding box detected by MegaDetector."""

    xyxy: Tuple[int, int, int, int]
    class_id: int
    class_name: str
    confidence: float


@dataclass
class LoadedImageBatch:
    """Result of loading and filtering a collection of image paths."""

    valid_paths: List[Path]
    skipped_broken: List[Tuple[Path, str]]
    skipped_duplicates: List[Tuple[Path, Path]]  # (duplicate_path, original_path)


def _sha256_file(path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def load_and_filter_images(paths_or_dir: Path | Iterable[Path]) -> LoadedImageBatch:
    """Load image paths, skipping broken/unreadable files and exact SHA-256 duplicates."""
    if isinstance(paths_or_dir, (str, Path)):
        root = Path(paths_or_dir)
        candidates = sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    else:
        candidates = [Path(p) for p in paths_or_dir]

    valid_paths: List[Path] = []
    skipped_broken: List[Tuple[Path, str]] = []
    skipped_duplicates: List[Tuple[Path, Path]] = []
    seen_hashes: dict[str, Path] = {}

    for path in candidates:
        if not path.exists():
            skipped_broken.append((path, "File does not exist"))
            continue

        # 1. Verify image integrity before hashing/processing
        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                img.load()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            skipped_broken.append((path, f"Broken or unreadable image: {exc}"))
            continue

        # 2. Check exact content duplicate via SHA-256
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
    """Return a copy of the image with color-coded bounding boxes and labels."""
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
        draw.rectangle([x1, label_y1, x1 + text_w + 8, label_y1 + text_h + 6], fill=color)
        draw.text((x1 + 4, label_y1 + 3), label, fill=(255, 255, 255), font=font)

    return annotated


class MegaDetectorRunner:
    """Wrapper around PytorchWildlife MegaDetectorV6."""

    def __init__(
        self,
        version: str = "MDV6-yolov10-e",
        device: Optional[str] = None,
        conf_threshold: float = 0.25,
    ) -> None:
        self.version = version
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.conf_threshold = conf_threshold
        self.model = pw_detection.MegaDetectorV6(
            device=self.device,
            pretrained=True,
            version=self.version,
        )

    def detect_image(self, image_path: Path) -> dict:
        """Run MegaDetector on one image and return boxes, count text, and annotated image."""
        results = self.model.single_image_detection(str(image_path))
        dets = results.get("detections")

        boxes: List[DetectionBox] = []
        if dets is not None and len(dets) > 0:
            for xyxy, cls_id, conf in zip(dets.xyxy, dets.class_id, dets.confidence):
                confidence = float(conf)
                if confidence < self.conf_threshold:
                    continue
                cid = int(cls_id)
                cname = MD_CLASS_NAMES.get(cid, f"class_{cid}")
                x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
                boxes.append(
                    DetectionBox(
                        xyxy=(x1, y1, x2, y2),
                        class_id=cid,
                        class_name=cname,
                        confidence=confidence,
                    )
                )

        animal_count = sum(1 for b in boxes if b.class_id == 0)
        person_vehicle_count = sum(1 for b in boxes if b.class_id in (1, 2))
        count_message = f"at least {animal_count} detected"

        with Image.open(image_path) as img:
            annotated = draw_detections(img, boxes)

        return {
            "file": str(image_path),
            "animal_count": animal_count,
            "person_vehicle_count": person_vehicle_count,
            "count_message": count_message,
            "boxes": boxes,
            "annotated_image": annotated,
        }
