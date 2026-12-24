"""Requirement 5: Evaluate on labelled GBIF photos from Tamil Nadu (held out from references)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.gbif import fetch_gbif_regional_test_photos
from src.production_pipeline import ProductionCanopyPipeline


def evaluate_tamil_nadu_gbif(
    pipeline: ProductionCanopyPipeline,
    per_class: int = 5,
    test_dir: str | Path = "gbif_tamilnadu_eval",
) -> Dict[str, Any]:
    """Run pipeline on unreferenced GBIF Tamil Nadu photos and report accuracy by animal group."""
    photos = fetch_gbif_regional_test_photos(
        country=pipeline.country,
        state_province=pipeline.state_province,
        per_class=per_class,
        out_dir=test_dir,
    )

    by_group: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "species_exact": 0, "genus_match": 0, "family_match": 0})
    mistakes: List[Dict[str, Any]] = []
    times_ms: List[float] = []

    for item in photos:
        recs, _ = pipeline.analyze_image(item["local_path"], save_to_store=False)
        if not recs:
            continue
        r = recs[0]
        if r.get("elapsed_ms"):
            times_ms.append(float(r["elapsed_ms"]))

        cls_name = item["true_class"]
        by_group[cls_name]["total"] += 1

        true_sp = item["true_species"].lower()
        true_gen = item["true_genus"].lower()
        true_fam = item["true_family"].lower()

        top3 = r.get("top3") or []
        pred_sp = (top3[0].get("species", "") if top3 else r.get("species", "")).lower()
        tax = r.get("taxonomy") or {}
        pred_gen = (tax.get("genus") or "").lower()
        pred_fam = (tax.get("family") or "").lower()
        conf = float(r.get("confidence", 0.0) or 0.0)

        sp_ok = true_sp in pred_sp or pred_sp in true_sp
        gen_ok = bool(true_gen and true_gen == pred_gen)
        fam_ok = bool(true_fam and true_fam == pred_fam)

        if sp_ok:
            by_group[cls_name]["species_exact"] += 1
        if gen_ok:
            by_group[cls_name]["genus_match"] += 1
        if fam_ok:
            by_group[cls_name]["family_match"] += 1

        if not sp_ok:
            mistakes.append({
                "file": Path(item["local_path"]).name,
                "group": cls_name,
                "true_species": item["true_species"],
                "predicted": r.get("species"),
                "global_id": r.get("global_id"),
                "confidence": round(conf, 4),
                "regional_status": r.get("regional_status"),
            })

    mistakes.sort(key=lambda x: x["confidence"], reverse=True)
    summary_groups = {}
    for g, st in by_group.items():
        tot = max(1, st["total"])
        summary_groups[g] = {
            "total": st["total"],
            "species_acc": round(st["species_exact"] / tot, 3),
            "genus_acc": round(st["genus_match"] / tot, 3),
            "family_acc": round(st["family_match"] / tot, 3),
        }

    return {
        "region": pipeline.region_name,
        "photos_evaluated": len(photos),
        "mean_time_ms": round(float(np.mean(times_ms)), 1) if times_ms else 0.0,
        "accuracy_by_animal_group": summary_groups,
        "worst_mistakes": mistakes[:8],
    }
