"""Production pipeline: MegaDetector V6 + pybioclip + GBIF checklist + Expert Memory + Persistence."""

from __future__ import annotations

import hashlib
import tempfile
import time as pytime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.embeddings import BioCLIP2Embedder, DINOv2Embedder, GlobalBioCLIPClassifier
from src.gbif import fetch_gbif_regional_checklist
from src.quality import assess_crop_quality
from src.step1_detection import DetectionBox, MegaDetectorRunner
from src.store import PersistentStore


class ProductionCanopyPipeline:
    """Real-world camera-trap & wildlife pipeline with GBIF regional ranking and expert memory."""

    def __init__(
        self,
        store: Optional[PersistentStore] = None,
        country: str = "IN",
        state_province: str = "Tamil Nadu",
        species_cutoff: float = 0.50,
        rank_cutoff: float = 0.55,
        expert_match_threshold: float = 0.88,
    ) -> None:
        self.store = store or PersistentStore()
        self.country = country.strip().upper()
        self.state_province = state_province.strip()
        self.region_name = f"{self.state_province}, {self.country}".strip(", ")
        self.species_cutoff = float(species_cutoff)
        self.rank_cutoff = float(rank_cutoff)
        self.expert_match_threshold = float(expert_match_threshold)

        # Load models once at startup
        self.detector = MegaDetectorRunner(version="MDV6-yolov10-e", conf_threshold=0.25)
        self.global_clf = GlobalBioCLIPClassifier(
            species_cutoff=self.species_cutoff,
            rank_cutoff=self.rank_cutoff,
        )
        self.bioclip = BioCLIP2Embedder()
        self.dinov2 = DINOv2Embedder()

        # Load or fetch GBIF regional checklist
        self.checklist = self.store.load_gbif_checklist(self.region_name)
        if not self.checklist:
            items = fetch_gbif_regional_checklist(
                country=self.country,
                state_province=self.state_province,
                facet_limit=300,
            )
            if items:
                self.store.save_gbif_checklist(self.region_name, items)
                self.checklist = self.store.load_gbif_checklist(self.region_name)

    def refresh_region_checklist(self, country: str, state_province: str) -> int:
        self.country = country.strip().upper()
        self.state_province = state_province.strip()
        self.region_name = f"{self.state_province}, {self.country}".strip(", ")
        self.checklist = self.store.load_gbif_checklist(self.region_name)
        if not self.checklist:
            items = fetch_gbif_regional_checklist(
                country=self.country,
                state_province=self.state_province,
                facet_limit=300,
            )
            if items:
                self.store.save_gbif_checklist(self.region_name, items)
                self.checklist = self.store.load_gbif_checklist(self.region_name)
        return len(self.checklist)

    def _match_expert_memory(self, bio_emb: np.ndarray) -> Optional[Dict[str, Any]]:
        mat, species, files = self.store.load_expert_index()
        if len(mat) == 0:
            return None
        sims = mat @ bio_emb
        best_i = int(np.argmax(sims))
        best_sim = float(sims[best_i])
        if best_sim >= self.expert_match_threshold:
            return {
                "species": species[best_i],
                "similarity": round(best_sim, 4),
                "reference_file": files[best_i],
            }
        return None

    @staticmethod
    def _format_bbox(box: DetectionBox, img_w: int, img_h: int) -> Dict[str, int]:
        """Serialize a DetectionBox as pixel coordinates plus image dimensions."""
        x1, y1, x2, y2 = box.xyxy
        return {
            "x1": int(x1),
            "y1": int(y1),
            "x2": int(x2),
            "y2": int(y2),
            "width": int(max(0, x2 - x1)),
            "height": int(max(0, y2 - y1)),
            "image_width": int(img_w),
            "image_height": int(img_h),
        }

    def _rank_with_gbif(self, g_res: Dict[str, Any]) -> Dict[str, Any]:
        """Prioritize GBIF regional checklist matches; flag strong non-regional matches."""
        top3 = g_res.get("top3", [])
        if not top3:
            return {
                "final_name": "unknown",
                "scientific_name": "unknown",
                "common_name": None,
                "regional_status": "unknown",
                "in_regional_checklist": False,
                "confidence": 0.0,
            }

        # Check if any top-3 candidate is in the regional GBIF checklist
        regional_hits = [
            c for c in top3 if c.get("species", "").strip().lower() in self.checklist
        ]
        best_global = top3[0]
        best_score = float(best_global.get("score", 0.0))

        if regional_hits and float(regional_hits[0]["score"]) >= self.species_cutoff:
            hit = regional_hits[0]
            cn, sn = hit.get("common_name", ""), hit["species"]
            name = f"{cn} ({sn})" if cn and cn.lower() != sn.lower() else sn
            return {
                "final_name": name,
                "scientific_name": sn,
                "common_name": cn if cn and cn.lower() != sn.lower() else None,
                "regional_status": "regional_match",
                "in_regional_checklist": True,
                "confidence": float(hit["score"]),
            }

        if best_score >= self.species_cutoff:
            in_reg = best_global["species"].strip().lower() in self.checklist
            cn, sn = best_global.get("common_name", ""), best_global["species"]
            name = f"{cn} ({sn})" if cn and cn.lower() != sn.lower() else sn
            return {
                "final_name": name,
                "scientific_name": sn,
                "common_name": cn if cn and cn.lower() != sn.lower() else None,
                "regional_status": "regional_match" if in_reg else "unexpected here, needs review",
                "in_regional_checklist": in_reg,
                "confidence": best_score,
            }

        # Species confidence < cutoff -> use genus / family / class / unknown
        global_id = g_res.get("global_id", "unknown")
        return {
            "final_name": global_id,
            "scientific_name": global_id,
            "common_name": None,
            "regional_status": "uncertain_rank",
            "in_regional_checklist": False,
            "confidence": best_score,
        }

    def analyze_image(
        self,
        path: str | Path,
        station: str = "",
        time: str = "",
        save_to_store: bool = True,
    ) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray]]:
        """Analyze one image safely, returning (records, annotated_rgb_array)."""
        t0 = pytime.perf_counter()
        img_path = Path(path)
        station_val = (station or "").strip()
        time_val = (time or "").strip()

        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                rgb_img = ImageOps.exif_transpose(im).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            return [
                {
                    "file": str(img_path),
                    "station": station_val,
                    "time": time_val,
                    "detection_type": "error",
                    "species": "error",
                    "scientific_name": "unreadable_file",
                    "common_name": None,
                    "global_id": "unreadable_file",
                    "regional_status": "error",
                    "status": "noise",
                    "confidence": 0.0,
                    "detector_confidence": None,
                    "bbox": None,
                    "taxonomy": {},
                    "top3": [],
                    "quality": {"flags": ["broken_file"]},
                    "embedding_path": "",
                    "elapsed_ms": round((pytime.perf_counter() - t0) * 1000.0, 1),
                    "explanation": f"Skipped broken/unreadable image: {exc}",
                }
            ], None

        det_out = self.detector.detect_image(img_path)
        boxes: List[DetectionBox] = det_out["boxes"]
        annotated_arr = np.asarray(det_out["annotated_image"])
        img_w, img_h = rgb_img.size
        stem = hashlib.md5(str(img_path).encode("utf-8")).hexdigest()[:10]

        # Whole-image fallback if MegaDetector finds no boxes
        if not boxes:
            g_res = self.global_clf.predict_crop(str(img_path))
            if not g_res["is_animal"]:
                elapsed = round((pytime.perf_counter() - t0) * 1000.0, 1)
                rec = {
                    "file": str(img_path),
                    "station": station_val,
                    "time": time_val,
                    "detection_type": "non_animal",
                    "species": "noise",
                    "scientific_name": g_res["global_id"],
                    "common_name": None,
                    "global_id": g_res["global_id"],
                    "regional_status": "non_animal",
                    "status": "noise",
                    "confidence": float(g_res["top3"][0]["score"]) if g_res["top3"] else 0.0,
                    "detector_confidence": None,
                    "bbox": None,
                    "taxonomy": g_res["taxonomy"],
                    "top3": g_res["top3"],
                    "quality": {"flags": ["empty_or_non_animal"]},
                    "embedding_path": "",
                    "elapsed_ms": elapsed,
                    "explanation": f"No detector box; classified as non-animal ({g_res['global_id']}).",
                }
                if save_to_store:
                    self.store.save_analysis_records([rec], self.region_name)
                return [rec], annotated_arr

            bio_e = self.bioclip.encode_images([rgb_img])[0]
            emb_path = str(self.store.emb_dir / f"{stem}_det0.npy")
            np.save(emb_path, bio_e.astype(np.float32))

            exp_hit = self._match_expert_memory(bio_e)
            if exp_hit:
                final_name = exp_hit["species"]
                scientific_name = final_name
                common_name = None
                reg_status = "expert_confirmed"
                conf = exp_hit["similarity"]
                expl = f"No detector box; matched expert-confirmed '{final_name}' (sim={conf:.3f})."
            else:
                ranked = self._rank_with_gbif(g_res)
                final_name = ranked["final_name"]
                scientific_name = ranked["scientific_name"]
                common_name = ranked["common_name"]
                reg_status = ranked["regional_status"]
                conf = ranked["confidence"]
                expl = f"No detector box (whole-image fallback). {reg_status}: {final_name}."

            elapsed = round((pytime.perf_counter() - t0) * 1000.0, 1)
            rec = {
                "file": str(img_path),
                "station": station_val,
                "time": time_val,
                "detection_type": "whole_image",
                "species": final_name,
                "scientific_name": scientific_name,
                "common_name": common_name,
                "global_id": g_res["global_id"],
                "regional_status": reg_status,
                "status": "known" if reg_status in ("regional_match", "expert_confirmed") else "ambiguous",
                "confidence": conf,
                "detector_confidence": None,
                "bbox": None,
                "taxonomy": g_res["taxonomy"],
                "top3": g_res["top3"],
                "quality": {"flags": ["no detector box"]},
                "embedding_path": emb_path,
                "elapsed_ms": elapsed,
                "explanation": expl,
            }
            if save_to_store:
                self.store.save_analysis_records([rec], self.region_name)
            return [rec], annotated_arr

        records: List[Dict[str, Any]] = []
        animal_boxes = [b for b in boxes if b.class_id == 0]
        for b in boxes:
            if b.class_id != 0:
                records.append({
                    "file": str(img_path),
                    "station": station_val,
                    "time": time_val,
                    "detection_type": b.class_name,
                    "species": f"noise ({b.class_name})",
                    "scientific_name": b.class_name,
                    "common_name": None,
                    "global_id": b.class_name,
                    "regional_status": "noise",
                    "status": "noise",
                    "confidence": round(b.confidence, 4),
                    "detector_confidence": round(float(b.confidence), 4),
                    "bbox": self._format_bbox(b, img_w, img_h),
                    "taxonomy": {},
                    "top3": [],
                    "quality": {"flags": [b.class_name]},
                    "embedding_path": "",
                    "elapsed_ms": 0.0,
                    "explanation": f"MegaDetector flagged {b.class_name} (conf={b.confidence:.2f}).",
                })

        if animal_boxes:
            crops = [rgb_img.crop(b.xyxy) for b in animal_boxes]
            bio_embs = self.bioclip.encode_images(crops)
            for idx, (box, crop, bio_e) in enumerate(zip(animal_boxes, crops, bio_embs)):
                tmp_crop = Path(tempfile.gettempdir()) / f"btc_prod_{stem}_{idx}.png"
                try:
                    crop.save(tmp_crop)
                    g_res = self.global_clf.predict_crop(str(tmp_crop))
                finally:
                    tmp_crop.unlink(missing_ok=True)
                qual = assess_crop_quality(crop, box.xyxy, (img_w, img_h), det_confidence=box.confidence)

                emb_path = str(self.store.emb_dir / f"{stem}_det{idx}.npy")
                np.save(emb_path, bio_e.astype(np.float32))

                exp_hit = self._match_expert_memory(bio_e)
                if exp_hit:
                    final_name = exp_hit["species"]
                    scientific_name = final_name
                    common_name = None
                    reg_status = "expert_confirmed"
                    conf = exp_hit["similarity"]
                    expl = f"Matched expert-confirmed '{final_name}' (sim={conf:.3f} >= {self.expert_match_threshold})."
                else:
                    ranked = self._rank_with_gbif(g_res)
                    final_name = ranked["final_name"]
                    scientific_name = ranked["scientific_name"]
                    common_name = ranked["common_name"]
                    reg_status = ranked["regional_status"]
                    conf = ranked["confidence"]
                    expl = f"{reg_status}: {final_name} (quality={','.join(qual['flags'])})."

                status = "known" if reg_status in ("regional_match", "expert_confirmed") else (
                    "unknown" if reg_status == "unexpected here, needs review" else "ambiguous"
                )
                elapsed = round((pytime.perf_counter() - t0) * 1000.0, 1)
                records.append({
                    "file": str(img_path),
                    "station": station_val,
                    "time": time_val,
                    "detection_type": "animal",
                    "species": final_name,
                    "scientific_name": scientific_name,
                    "common_name": common_name,
                    "global_id": g_res["global_id"],
                    "regional_status": reg_status,
                    "status": status,
                    "confidence": round(conf, 4),
                    "detector_confidence": round(float(box.confidence), 4),
                    "bbox": self._format_bbox(box, img_w, img_h),
                    "taxonomy": g_res["taxonomy"],
                    "top3": g_res["top3"],
                    "quality": qual,
                    "embedding_path": emb_path,
                    "elapsed_ms": elapsed,
                    "explanation": expl,
                })

        if save_to_store and records:
            self.store.save_analysis_records(records, self.region_name)
        return records, annotated_arr
