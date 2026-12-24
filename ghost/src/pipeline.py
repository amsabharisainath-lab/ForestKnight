"""Steps 3-6: Full open-set camera-trap analysis pipeline, clustering, and explanations."""

from __future__ import annotations

import hashlib
import json
import tempfile
import time as pytime
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hdbscan
import numpy as np
from PIL import Image, ImageOps

from src.embeddings import BioCLIP2Embedder, DINOv2Embedder, GlobalBioCLIPClassifier
from src.quality import assess_crop_quality
from src.step1_detection import DetectionBox, MegaDetectorRunner, draw_detections


class ReferenceIndex:
    """Stores normalized BioCLIP 2 reference crop embeddings and metadata."""

    def __init__(
        self,
        embeddings: np.ndarray,
        species: List[str],
        files: List[str],
        method: str = "knn",
        unknown_distance_threshold: float = 0.25,
        margin_threshold: float = 0.03,
        k: int = 5,
    ) -> None:
        self.embeddings = embeddings.astype(np.float32)
        self.species = list(species)
        self.files = list(files)
        self.unique_species = sorted(set(self.species))
        self.method = method
        self.unknown_distance_threshold = float(unknown_distance_threshold)
        self.margin_threshold = float(margin_threshold)
        self.k = int(k)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "reference_index.npz", embeddings=self.embeddings)
        meta = {
            "species": self.species,
            "files": self.files,
            "method": self.method,
            "unknown_distance_threshold": self.unknown_distance_threshold,
            "margin_threshold": self.margin_threshold,
            "k": self.k,
        }
        (directory / "reference_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "ReferenceIndex":
        data = np.load(directory / "reference_index.npz")
        meta = json.loads((directory / "reference_meta.json").read_text(encoding="utf-8"))
        return cls(
            embeddings=data["embeddings"],
            species=meta["species"],
            files=meta["files"],
            method=meta.get("method", "knn"),
            unknown_distance_threshold=meta.get("unknown_distance_threshold", 0.25),
            margin_threshold=meta.get("margin_threshold", 0.03),
            k=meta.get("k", 5),
        )

    def query(
        self,
        query_emb: np.ndarray,
        zero_shot_probs: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Query reference index for species scores, cosine distance, and 3 nearest examples."""
        sims = self.embeddings @ query_emb  # (N_ref,)
        top_idx = np.argsort(-sims)
        max_sim = float(sims[top_idx[0]])
        min_distance = float(1.0 - max_sim)

        nearest_examples = [
            {
                "file": self.files[int(idx)],
                "species": self.species[int(idx)],
                "similarity": round(float(sims[int(idx)]), 4),
            }
            for idx in top_idx[:3]
        ]

        if self.method == "zero_shot" and zero_shot_probs is not None:
            scores = {sp: float(p) for sp, p in zip(self.unique_species, zero_shot_probs)}
        else:
            # Distance-weighted cosine kNN over top-k reference crops
            k_idx = top_idx[: min(self.k, len(top_idx))]
            species_scores: Dict[str, float] = defaultdict(float)
            total = 0.0
            for idx in k_idx:
                w = max(0.0, float(sims[int(idx)]))
                species_scores[self.species[int(idx)]] += w
                total += w
            scores = {
                sp: (species_scores.get(sp, 0.0) / total if total > 0 else 0.0)
                for sp in self.unique_species
            }

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top3 = [{"species": sp, "score": round(float(sc), 4)} for sp, sc in ranked[:3]]
        margin = (
            float(ranked[0][1] - ranked[1][1])
            if len(ranked) >= 2
            else float(ranked[0][1])
        )

        return {
            "top_species": ranked[0][0],
            "top_score": float(ranked[0][1]),
            "second_species": ranked[1][0] if len(ranked) >= 2 else "",
            "second_score": float(ranked[1][1]) if len(ranked) >= 2 else 0.0,
            "margin": round(margin, 4),
            "top3": top3,
            "distance": round(min_distance, 4),
            "nearest_examples": nearest_examples,
        }


def cluster_unknown_embeddings(
    dinov2_embeddings: np.ndarray,
    min_cluster_size: int = 3,
    min_samples: int = 2,
) -> Dict[str, Any]:
    """Group unknown crops using DINOv2-base + HDBSCAN into UNK-001, UNK-002, or unassigned."""
    n = len(dinov2_embeddings)
    if n == 0:
        return {"labels": [], "group_names": [], "clusters": {}}
    if n < min_cluster_size:
        return {
            "labels": [-1] * n,
            "group_names": ["unassigned"] * n,
            "clusters": {},
        }

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",  # Euclidean on L2-normalized vectors is monotonic with cosine distance
    )
    labels = clusterer.fit_predict(dinov2_embeddings).tolist()

    unique_clusters = sorted(c for c in set(labels) if c >= 0)
    id_to_name = {cid: f"UNK-{idx + 1:03d}" for idx, cid in enumerate(unique_clusters)}
    group_names = [id_to_name.get(lbl, "unassigned") for lbl in labels]

    clusters: Dict[str, List[int]] = defaultdict(list)
    for idx, gname in enumerate(group_names):
        clusters[gname].append(idx)

    return {
        "labels": labels,
        "group_names": group_names,
        "clusters": dict(clusters),
    }


class BeyondTheCanopyPipeline:
    """End-to-end camera-trap image analysis pipeline."""

    def __init__(
        self,
        detector: MegaDetectorRunner,
        bioclip: BioCLIP2Embedder,
        dinov2: DINOv2Embedder,
        ref_index: ReferenceIndex,
        embedding_dir: Path,
        global_classifier: Optional[GlobalBioCLIPClassifier] = None,
    ) -> None:
        self.detector = detector
        self.bioclip = bioclip
        self.dinov2 = dinov2
        self.ref_index = ref_index
        self.embedding_dir = Path(embedding_dir)
        self.embedding_dir.mkdir(parents=True, exist_ok=True)
        self.text_emb = self.bioclip.encode_species_prompts(self.ref_index.unique_species)
        self.global_classifier = global_classifier

    def _save_embedding(self, stem: str, idx: int, emb: np.ndarray) -> str:
        out_path = self.embedding_dir / f"{stem}_det{idx}.npy"
        np.save(out_path, emb.astype(np.float32))
        return str(out_path)

    def analyze_image(
        self,
        path: str | Path,
        station: str = "",
        time: str = "",
    ) -> Tuple[List[Dict[str, Any]], Image.Image]:
        """Analyze one camera-trap image and return (records, annotated_image)."""
        t_start = pytime.perf_counter()
        img_path = Path(path)
        station_val = station if station is not None else ""
        time_val = time if time is not None else ""

        det_out = self.detector.detect_image(img_path)
        boxes: List[DetectionBox] = det_out["boxes"]
        annotated: Image.Image = det_out["annotated_image"]

        with Image.open(img_path) as raw_img:
            rgb_img = ImageOps.exif_transpose(raw_img).convert("RGB")
        img_w, img_h = rgb_img.size

        # No detections at all -> whole-image fallback via GlobalBioCLIPClassifier
        if not boxes:
            if self.global_classifier is not None:
                g_res = self.global_classifier.predict_crop(str(img_path))
                if not g_res["is_animal"]:
                    elapsed_ms = round((pytime.perf_counter() - t_start) * 1000.0, 1)
                    return [
                        {
                            "file": str(img_path),
                            "station": station_val,
                            "time": time_val,
                            "species": "noise",
                            "global_id": g_res["global_id"],
                            "taxonomy": g_res["taxonomy"],
                            "top3": g_res["top3"],
                            "status": "noise",
                            "distance": None,
                            "threshold": self.ref_index.unknown_distance_threshold,
                            "quality": {"flags": ["empty_or_non_animal"], "is_low_quality": False},
                            "nearest_examples": [],
                            "embedding_path": "",
                            "unknown_group": "",
                            "elapsed_ms": elapsed_ms,
                            "explanation": f"No detector box and whole-image BioCLIP 2 classified as non-animal ({g_res['global_id']}); recorded as noise.",
                        }
                    ], annotated

                # Small animal / insect / worm / reptile missed by MegaDetector
                bio_e = self.bioclip.encode_images([rgb_img])[0]
                dino_e = self.dinov2.encode_images([rgb_img])[0]
                zs_p = self.bioclip.zero_shot_probs(bio_e[None, :], self.text_emb)[0]
                qres = self.ref_index.query(bio_e, zero_shot_probs=zs_p)
                dist = qres["distance"]
                thresh = self.ref_index.unknown_distance_threshold
                stem = hashlib.md5(str(img_path).encode("utf-8")).hexdigest()[:10]
                emb_path = self._save_embedding(stem, 0, dino_e)
                local_status = "known" if dist <= thresh else "unknown"
                elapsed_ms = round((pytime.perf_counter() - t_start) * 1000.0, 1)
                return [
                    {
                        "file": str(img_path),
                        "station": station_val,
                        "time": time_val,
                        "species": qres["top_species"] if local_status == "known" else "unknown",
                        "global_id": g_res["global_id"],
                        "taxonomy": g_res["taxonomy"],
                        "top3": g_res["top3"],
                        "status": local_status,
                        "distance": dist,
                        "threshold": thresh,
                        "quality": {"flags": ["no detector box"], "is_low_quality": False},
                        "nearest_examples": qres["nearest_examples"],
                        "embedding_path": emb_path,
                        "unknown_group": "",
                        "elapsed_ms": elapsed_ms,
                        "explanation": f"No detector box (whole-image fallback). Global ID: {g_res['global_id']}. Local status: {local_status} (dist={dist:.3f} vs {thresh:.3f}).",
                    }
                ], annotated

            elapsed_ms = round((pytime.perf_counter() - t_start) * 1000.0, 1)
            return [
                {
                    "file": str(img_path),
                    "station": station_val,
                    "time": time_val,
                    "species": "noise",
                    "global_id": "none",
                    "taxonomy": {},
                    "top3": [],
                    "status": "noise",
                    "distance": None,
                    "threshold": self.ref_index.unknown_distance_threshold,
                    "quality": {"flags": ["empty_frame"], "is_low_quality": False},
                    "nearest_examples": [],
                    "embedding_path": "",
                    "unknown_group": "",
                    "elapsed_ms": elapsed_ms,
                    "explanation": "No animals, people, or vehicles detected; recorded as noise.",
                }
            ], annotated

        records: List[Dict[str, Any]] = []
        stem = hashlib.md5(str(img_path).encode("utf-8")).hexdigest()[:10]

        animal_boxes = [b for b in boxes if b.class_id == 0]
        noise_boxes = [b for b in boxes if b.class_id in (1, 2)]

        # Flag people and vehicles as noise
        for nbox in noise_boxes:
            records.append({
                "file": str(img_path),
                "station": station_val,
                "time": time_val,
                "species": f"noise ({nbox.class_name})",
                "top3": [],
                "status": "noise",
                "distance": None,
                "threshold": self.ref_index.unknown_distance_threshold,
                "quality": {"flags": [nbox.class_name], "is_low_quality": False, "det_confidence": round(nbox.confidence, 4)},
                "nearest_examples": [],
                "embedding_path": "",
                "unknown_group": "",
                "explanation": f"MegaDetector flagged a {nbox.class_name} (conf={nbox.confidence:.2f}); stored as noise.",
            })

        if not animal_boxes:
            return records, annotated

        crops = [rgb_img.crop(b.xyxy) for b in animal_boxes]
        bio_embs = self.bioclip.encode_images(crops)
        dino_embs = self.dinov2.encode_images(crops)
        zs_probs = self.bioclip.zero_shot_probs(bio_embs, self.text_emb)

        for idx, (box, crop, bio_e, dino_e, zs_p) in enumerate(
            zip(animal_boxes, crops, bio_embs, dino_embs, zs_probs)
        ):
            qual = assess_crop_quality(crop, box.xyxy, (img_w, img_h), det_confidence=box.confidence)
            qres = self.ref_index.query(bio_e, zero_shot_probs=zs_p)

            g_res = None
            if self.global_classifier is not None:
                tmp_crop = Path(tempfile.gettempdir()) / f"btc_crop_{stem}_{idx}.png"
                crop.save(tmp_crop)
                g_res = self.global_classifier.predict_crop(str(tmp_crop))

            dist = qres["distance"]
            thresh = self.ref_index.unknown_distance_threshold
            margin = qres["margin"]
            margin_thresh = self.ref_index.margin_threshold
            emb_path = self._save_embedding(stem, idx, dino_e)

            # Decision logic: unknown vs ambiguous vs known (local reference)
            if qual["is_low_quality"]:
                status = "ambiguous"
                species_out = "ambiguous"
                reason = (
                    f"Low crop quality ({', '.join(qual['flags'])}); top local guess is "
                    f"{qres['top_species']} (dist={dist:.3f} vs thresh={thresh:.3f})."
                )
            elif dist > thresh:
                if dist <= thresh + 0.02:
                    status = "ambiguous"
                    species_out = "ambiguous"
                    reason = (
                        f"Borderline distance ({dist:.3f} vs thresh={thresh:.3f}); "
                        f"closest local match is {qres['top_species']}."
                    )
                else:
                    status = "unknown"
                    species_out = "unknown"
                    reason = (
                        f"Unfamiliar to local forest reference: cosine distance {dist:.3f} > {thresh:.3f}. "
                        f"Closest local reference is {qres['top_species']}."
                    )
            elif margin < margin_thresh:
                status = "ambiguous"
                species_out = f"ambiguous ({qres['top_species']} / {qres['second_species']})"
                reason = (
                    f"Top two local species are too close ({qres['top_species']} vs {qres['second_species']}, "
                    f"margin={margin:.3f} < {margin_thresh:.3f})."
                )
            else:
                status = "known"
                species_out = qres["top_species"]
                reason = (
                    f"Matched local {species_out} (dist={dist:.3f} <= {thresh:.3f}, "
                    f"quality={','.join(qual['flags'])})."
                )

            elapsed_ms = round((pytime.perf_counter() - t_start) * 1000.0, 1)
            records.append({
                "file": str(img_path),
                "station": station_val,
                "time": time_val,
                "species": species_out,
                "global_id": g_res["global_id"] if g_res else species_out,
                "taxonomy": g_res["taxonomy"] if g_res else {},
                "top3": g_res["top3"] if g_res else qres["top3"],
                "status": status,
                "distance": dist,
                "threshold": thresh,
                "quality": qual,
                "nearest_examples": qres["nearest_examples"],
                "embedding_path": emb_path,
                "unknown_group": "",
                "elapsed_ms": elapsed_ms,
                "explanation": reason,
            })

        return records, annotated
