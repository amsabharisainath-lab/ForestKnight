"""Step 2: LILA BC Caltech Camera Traps subset builder with location-disjoint splits."""

from __future__ import annotations

import json
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

CALTECH_META_URL = (
    "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_camera_traps.json.zip"
)
CALTECH_IMAGE_BASE = (
    "https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images"
)

EXCLUDED_CATEGORIES = {"empty", "car", "person", "unidentified", "unknown", "other"}


def download_caltech_metadata(work_dir: Path) -> Path:
    """Download and extract caltech_camera_traps.json if not already cached."""
    work_dir.mkdir(parents=True, exist_ok=True)
    zip_path = work_dir / "caltech_camera_traps.json.zip"
    json_path = work_dir / "caltech_camera_traps.json"
    if json_path.exists():
        return json_path

    if not zip_path.exists():
        req = urllib.request.Request(CALTECH_META_URL, headers={"User-Agent": "BeyondTheCanopy/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, zip_path.open("wb") as f:
            f.write(resp.read())

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.endswith(".json"):
                with zf.open(member) as src, json_path.open("wb") as dst:
                    dst.write(src.read())
                break
    return json_path


def build_location_disjoint_split(
    meta_json_path: Path,
    n_known: int = 10,
    n_hidden: int = 3,
    max_per_species: int = 36,
    max_noise: int = 30,
    seed: int = 42,
) -> Dict[str, object]:
    """Select 10 known + 3 hidden species + noise and split by camera location."""
    import random

    rng = random.Random(seed)
    data = json.loads(meta_json_path.read_text(encoding="utf-8"))

    cat_id_to_name = {c["id"]: c["name"] for c in data["categories"]}
    img_by_id = {im["id"]: im for im in data["images"]}

    # Group single-species images by category
    cat_images: Dict[str, List[dict]] = defaultdict(list)
    img_cats: Dict[str, set] = defaultdict(set)
    for ann in data["annotations"]:
        img_cats[ann["image_id"]].add(cat_id_to_name[ann["category_id"]])

    for img_id, cats in img_cats.items():
        if len(cats) != 1:
            continue
        cat_name = next(iter(cats))
        im = img_by_id.get(img_id)
        if im is not None:
            cat_images[cat_name].append(im)

    # Pick top (n_known + n_hidden) wildlife species with >= 3 distinct locations
    candidates = []
    for cat_name, imgs in cat_images.items():
        if cat_name.lower() in EXCLUDED_CATEGORIES:
            continue
        locs = {im.get("location", "unknown") for im in imgs}
        if len(locs) >= 3 and len(imgs) >= 15:
            candidates.append((cat_name, len(imgs), len(locs)))

    candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
    selected = [c[0] for c in candidates[: n_known + n_hidden]]
    if len(selected) < n_known + n_hidden:
        raise RuntimeError(f"Only found {len(selected)} eligible species, need {n_known + n_hidden}")

    # Deterministically pick 3 hidden species from the middle-to-tail of selected
    hidden_species = selected[n_known : n_known + n_hidden]
    known_species = selected[:n_known]

    splits: Dict[str, List[dict]] = {"reference": [], "validation": [], "test": []}

    def _assign_by_location(species_name: str, imgs: List[dict], is_hidden: bool) -> None:
        by_loc: Dict[str, List[dict]] = defaultdict(list)
        for im in imgs:
            by_loc[str(im.get("location", im.get("seq_id", im["id"])))].append(im)

        loc_keys = sorted(by_loc.keys())
        rng.shuffle(loc_keys)

        # Split locations: ~50% ref (known only), ~25% val, ~25% test
        if is_hidden:
            mid = max(1, len(loc_keys) // 2)
            loc_split = {"validation": loc_keys[:mid], "test": loc_keys[mid:]}
        else:
            n_ref = max(1, int(round(0.5 * len(loc_keys))))
            n_val = max(1, int(round(0.25 * len(loc_keys))))
            if n_ref + n_val >= len(loc_keys):
                n_ref = max(1, len(loc_keys) - 2)
                n_val = 1
            loc_split = {
                "reference": loc_keys[:n_ref],
                "validation": loc_keys[n_ref : n_ref + n_val],
                "test": loc_keys[n_ref + n_val :],
            }

        per_split_cap = max(6, max_per_species // (2 if is_hidden else 3))
        for split_name, lkeys in loc_split.items():
            chosen: List[dict] = []
            for lk in lkeys:
                loc_imgs = list(by_loc[lk])
                rng.shuffle(loc_imgs)
                for im in loc_imgs:
                    if len(chosen) >= per_split_cap:
                        break
                    chosen.append({
                        "image_id": im["id"],
                        "file_name": im["file_name"],
                        "url": f"{CALTECH_IMAGE_BASE}/{im['file_name']}",
                        "species": species_name,
                        "is_hidden": is_hidden,
                        "is_noise": False,
                        "location": str(im.get("location", "")),
                        "date_captured": str(im.get("date_captured", "")),
                        "seq_id": str(im.get("seq_id", "")),
                    })
            splits[split_name].extend(chosen)

    for sp in known_species:
        _assign_by_location(sp, cat_images[sp], is_hidden=False)
    for sp in hidden_species:
        _assign_by_location(sp, cat_images[sp], is_hidden=True)

    # Add noise samples (empty, car, person) to validation and test only
    noise_imgs: List[dict] = []
    for ncat in ("empty", "car", "person"):
        imgs = list(cat_images.get(ncat, []))
        rng.shuffle(imgs)
        for im in imgs[: max(1, max_noise // 3)]:
            noise_imgs.append({
                "image_id": im["id"],
                "file_name": im["file_name"],
                "url": f"{CALTECH_IMAGE_BASE}/{im['file_name']}",
                "species": ncat,
                "is_hidden": False,
                "is_noise": True,
                "location": str(im.get("location", "")),
                "date_captured": str(im.get("date_captured", "")),
                "seq_id": str(im.get("seq_id", "")),
            })
    rng.shuffle(noise_imgs)
    half = len(noise_imgs) // 2
    splits["validation"].extend(noise_imgs[:half])
    splits["test"].extend(noise_imgs[half:])

    return {
        "known_species": known_species,
        "hidden_species": hidden_species,
        "splits": splits,
    }


def download_split_images(
    dataset_manifest: Dict[str, object],
    output_dir: Path,
) -> Dict[str, List[dict]]:
    """Download images for each split, skipping any failed or unreadable files."""
    from PIL import Image, UnidentifiedImageError

    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded_splits: Dict[str, List[dict]] = {}

    for split_name, records in dataset_manifest["splits"].items():
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        valid_records: List[dict] = []
        for rec in records:
            local_path = split_dir / Path(rec["file_name"]).name
            if not local_path.exists():
                try:
                    req = urllib.request.Request(
                        rec["url"], headers={"User-Agent": "BeyondTheCanopy/1.0"}
                    )
                    with urllib.request.urlopen(req, timeout=20) as resp, local_path.open("wb") as f:
                        f.write(resp.read())
                except Exception:
                    continue
            try:
                with Image.open(local_path) as img:
                    img.verify()
            except (UnidentifiedImageError, OSError, ValueError):
                local_path.unlink(missing_ok=True)
                continue

            rec_copy = dict(rec)
            rec_copy["local_path"] = str(local_path)
            valid_records.append(rec_copy)

        downloaded_splits[split_name] = valid_records
    return downloaded_splits
