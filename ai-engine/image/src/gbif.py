"""GBIF API client for regional Animalia checklists and labelled regional test photos."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

GBIF_OCC_SEARCH = "https://api.gbif.org/v1/occurrence/search"
GBIF_SPECIES_API = "https://api.gbif.org/v1/species"


def _get_json(url: str, timeout: int = 30) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "BeyondTheCanopy/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_gbif_regional_checklist(
    country: str = "IN",
    state_province: str = "Tamil Nadu",
    facet_limit: int = 400,
) -> List[Dict[str, Any]]:
    """Fetch Animalia (kingdomKey=1) species checklist from GBIF for a region."""
    params: Dict[str, Any] = {
        "kingdomKey": 1,
        "occurrenceStatus": "PRESENT",
        "facet": "speciesKey",
        "facetLimit": facet_limit,
        "limit": 0,
    }
    if country:
        params["country"] = country.strip().upper()
    if state_province:
        params["stateProvince"] = state_province.strip()

    url = f"{GBIF_OCC_SEARCH}?{urllib.parse.urlencode(params)}"
    data = _get_json(url, timeout=45)

    facets = data.get("facets", [])
    if not facets:
        return []

    counts = facets[0].get("counts", [])
    checklist: List[Dict[str, Any]] = []
    for item in counts:
        sp_key = item.get("name")
        occ_count = int(item.get("count", 0))
        if not sp_key:
            continue
        try:
            sp_info = _get_json(f"{GBIF_SPECIES_API}/{sp_key}", timeout=15)
        except Exception:
            continue

        canonical = (sp_info.get("canonicalName") or sp_info.get("species") or "").strip()
        if not canonical:
            continue

        checklist.append({
            "species_key": int(sp_key),
            "canonical_name": canonical,
            "scientific_name": (sp_info.get("scientificName") or canonical).strip(),
            "vernacular_name": (sp_info.get("vernacularName") or "").strip(),
            "kingdom": sp_info.get("kingdom", "Animalia"),
            "phylum": sp_info.get("phylum", ""),
            "class": sp_info.get("class", ""),
            "order": sp_info.get("order", ""),
            "family": sp_info.get("family", ""),
            "genus": sp_info.get("genus", ""),
            "occurrence_count": occ_count,
            "region": f"{state_province}, {country}".strip(", "),
        })

    return checklist


def fetch_gbif_regional_test_photos(
    country: str = "IN",
    state_province: str = "Tamil Nadu",
    class_keys: Optional[Dict[str, int]] = None,
    per_class: int = 6,
    out_dir: str | Path = "gbif_test_photos",
) -> List[Dict[str, Any]]:
    """Download labelled StillImage Animalia occurrences from GBIF for regional testing."""
    if class_keys is None:
        # GBIF backbone classKeys: Mammalia=359, Aves=212, Reptilia=358, Amphibia=131, Insecta=216
        class_keys = {
            "Mammalia": 359,
            "Aves": 212,
            "Reptilia": 358,
            "Amphibia": 131,
            "Insecta": 216,
        }

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []

    for cls_name, cls_key in class_keys.items():
        params = {
            "kingdomKey": 1,
            "classKey": cls_key,
            "mediaType": "StillImage",
            "occurrenceStatus": "PRESENT",
            "limit": max(20, per_class * 4),
        }
        if country:
            params["country"] = country.strip().upper()
        if state_province:
            params["stateProvince"] = state_province.strip()

        url = f"{GBIF_OCC_SEARCH}?{urllib.parse.urlencode(params)}"
        try:
            data = _get_json(url, timeout=30)
        except Exception:
            continue

        saved_for_class = 0
        for occ in data.get("results", []):
            if saved_for_class >= per_class:
                break
            species_name = (occ.get("species") or "").strip()
            if not species_name:
                continue
            media = occ.get("media") or []
            img_url = next(
                (m.get("identifier") for m in media if m.get("identifier", "").lower().startswith("http")),
                None,
            )
            if not img_url:
                continue

            gbif_id = occ.get("gbifID", saved_for_class)
            local_file = out_path / f"{cls_name}_{gbif_id}.jpg"
            if not local_file.exists():
                try:
                    req = urllib.request.Request(img_url, headers={"User-Agent": "BeyondTheCanopy/1.0"})
                    with urllib.request.urlopen(req, timeout=15) as r, local_file.open("wb") as f:
                        f.write(r.read())
                except Exception:
                    continue

            records.append({
                "gbif_id": str(gbif_id),
                "local_path": str(local_file),
                "true_species": species_name,
                "true_genus": (occ.get("genus") or "").strip(),
                "true_family": (occ.get("family") or "").strip(),
                "true_class": cls_name,
                "state_province": occ.get("stateProvince", state_province),
                "country": occ.get("countryCode", country),
            })
            saved_for_class += 1

    return records
