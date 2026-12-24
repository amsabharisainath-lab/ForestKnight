"""Step 1: Clean all 6 Ghost Population CSVs and generate a detailed cleaning report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan", "-"}


def _clean_str_series(s: pd.Series, case: str = "upper") -> pd.Series:
    cleaned = s.astype(str).str.strip()
    cleaned = cleaned.where(~cleaned.str.lower().isin(MISSING_TOKENS), np.nan)
    if case == "upper":
        return cleaned.str.upper()
    if case == "lower":
        return cleaned.str.lower()
    return cleaned


def _parse_bool01(s: pd.Series) -> Tuple[pd.Series, int, int]:
    """Map true/false/1/0 strings to 1.0/0.0/NaN; return (series, tf_mapped, invalid_count)."""
    raw = s.astype(str).str.strip().str.lower()
    tf_mapped = int(raw.isin({"true", "false"}).sum())
    mapping = {"true": 1.0, "false": 0.0, "1": 1.0, "1.0": 1.0, "0": 0.0, "0.0": 0.0}
    out = raw.map(mapping)
    non_missing = ~raw.isin(MISSING_TOKENS)
    invalid = int((non_missing & out.isna()).sum())
    return out.astype(float), tf_mapped, invalid


def _parse_numeric(s: pd.Series, allow_percent: bool = False) -> Tuple[pd.Series, int]:
    """Parse numeric column, optionally converting '%' strings to decimals."""
    raw = s.astype(str).str.strip()
    is_missing = raw.str.lower().isin(MISSING_TOKENS)
    pct_count = 0
    if allow_percent:
        has_pct = raw.str.endswith("%", na=False)
        pct_count = int(has_pct.sum())
        num_no_pct = pd.to_numeric(raw.where(~has_pct, raw.str.rstrip("%").str.strip()), errors="coerce")
        num = np.where(has_pct, num_no_pct / 100.0, num_no_pct)
        out = pd.Series(num, index=s.index, dtype=float)
    else:
        out = pd.to_numeric(raw.where(~is_missing, np.nan), errors="coerce").astype(float)
    out[is_missing] = np.nan
    return out, pct_count


def _clip_or_null_range(
    s: pd.Series, low: float | None = None, high: float | None = None
) -> Tuple[pd.Series, int]:
    """Set values outside [low, high] to NaN and return count of invalidated values."""
    bad = pd.Series(False, index=s.index)
    if low is not None:
        bad = bad | (s < low)
    if high is not None:
        bad = bad | (s > high)
    bad = bad & s.notna()
    out = s.where(~bad, np.nan)
    return out, int(bad.sum())


def _dedup_keep_most_complete(df: pd.DataFrame, key_cols: List[str]) -> Tuple[pd.DataFrame, int]:
    """Remove duplicate keys after sorting so the row with fewest NaNs is kept."""
    before = len(df)
    df = df.copy()
    df["_non_null_cnt"] = df.notna().sum(axis=1)
    df = df.sort_values("_non_null_cnt", ascending=False)
    df = df.drop_duplicates(subset=key_cols, keep="first")
    df = df.drop(columns=["_non_null_cnt"]).sort_values(key_cols).reset_index(drop=True)
    return df, before - len(df)


def clean_all_data(
    data_dir: str | Path = "ghost_data",
    cleaned_dir: str | Path = "ghost/cleaned",
    outputs_dir: str | Path = "ghost/outputs",
) -> Dict[str, Any]:
    """Clean all 6 CSVs, save cleaned tables, and write cleaning_report.json & .md."""
    data_path = Path(data_dir)
    out_clean = Path(cleaned_dir)
    out_dir = Path(outputs_dir)
    out_clean.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {"tables": {}, "notes": []}

    # 1. sites.csv
    sites = pd.read_csv(data_path / "sites.csv", dtype=str, keep_default_na=False)
    sites["site_id"] = _clean_str_series(sites["site_id"], "upper")
    sites["region"] = _clean_str_series(sites["region"], "upper")
    for col in ("elevation_m", "audit_cost"):
        sites[col], _ = _parse_numeric(sites[col])
        sites[col], n_bad = _clip_or_null_range(sites[col], low=0.0)
    for col in ("initial_canopy", "initial_isolation"):
        sites[col], _ = _parse_numeric(sites[col])
        sites[col], _ = _clip_or_null_range(sites[col], low=0.0, high=1.0)
    sites, n_dup = _dedup_keep_most_complete(sites, ["site_id"])
    sites.to_csv(out_clean / "sites.csv", index=False)
    report["tables"]["sites"] = {"rows_after": len(sites), "duplicates_removed": n_dup}

    # 2. species.csv
    species = pd.read_csv(data_path / "species.csv", dtype=str, keep_default_na=False)
    species["species_id"] = _clean_str_series(species["species_id"], "upper")
    species["guild"] = _clean_str_series(species["guild"], "lower")
    for col in ("audio_suitability", "camera_suitability"):
        species[col], _ = _parse_numeric(species[col])
        species[col], _ = _clip_or_null_range(species[col], low=0.0, high=1.0)
    species["conservation_weight"], _ = _parse_numeric(species["conservation_weight"])
    species["conservation_weight"], _ = _clip_or_null_range(species["conservation_weight"], low=0.0)
    species, n_dup = _dedup_keep_most_complete(species, ["species_id"])
    species.to_csv(out_clean / "species.csv", index=False)
    report["tables"]["species"] = {"rows_after": len(species), "duplicates_removed": n_dup}

    # 3. habitat_by_wave.csv
    hab = pd.read_csv(data_path / "habitat_by_wave.csv", dtype=str, keep_default_na=False)
    hab_raw_rows = len(hab)
    hab["site_id"] = _clean_str_series(hab["site_id"], "upper")
    hab["wave"] = _clean_str_series(hab["wave"], "upper")
    hab_oob = 0
    for col in ("canopy_fraction", "fragmentation", "disturbance_index", "water_availability"):
        hab[col], _ = _parse_numeric(hab[col])
        hab[col], bad = _clip_or_null_range(hab[col], low=0.0, high=1.0)
        hab_oob += bad
    hab, n_dup = _dedup_keep_most_complete(hab, ["site_id", "wave"])
    hab.to_csv(out_clean / "habitat_by_wave.csv", index=False)
    report["tables"]["habitat_by_wave"] = {
        "rows_before": hab_raw_rows,
        "rows_after": len(hab),
        "duplicates_removed": n_dup,
        "out_of_0_1_set_missing": hab_oob,
        "missing_cells": int(hab.isna().sum().sum()),
    }

    # 4. surveys.csv
    surv = pd.read_csv(data_path / "surveys.csv", dtype=str, keep_default_na=False)
    surv_raw_rows = len(surv)
    surv["survey_id"] = _clean_str_series(surv["survey_id"], "upper")
    surv["site_id"] = _clean_str_series(surv["site_id"], "upper")
    surv["wave"] = _clean_str_series(surv["wave"], "upper")
    surv["modality"] = _clean_str_series(surv["modality"], "lower")
    surv["firmware"] = _clean_str_series(surv["firmware"], "upper")
    surv["time_of_day"] = _clean_str_series(surv["time_of_day"], "lower")
    surv["replicate"], _ = _parse_numeric(surv["replicate"])

    neg_minutes = 0
    for col in ("scheduled_minutes", "active_minutes"):
        surv[col], _ = _parse_numeric(surv[col])
        surv[col], bad = _clip_or_null_range(surv[col], low=0.0)
        neg_minutes += bad

    surv_oob = 0
    for col in ("noise_index", "obstruction_index", "rain_index"):
        surv[col], _ = _parse_numeric(surv[col])
        surv[col], bad = _clip_or_null_range(surv[col], low=0.0, high=1.0)
        surv_oob += bad

    surv, n_dup = _dedup_keep_most_complete(surv, ["survey_id"])

    # Flag active_minutes > scheduled_minutes and cap effort at scheduled_minutes
    active_gt_sched = (
        surv["active_minutes"].notna()
        & surv["scheduled_minutes"].notna()
        & (surv["active_minutes"] > surv["scheduled_minutes"])
    )
    n_active_gt_sched = int(active_gt_sched.sum())
    surv["active_gt_scheduled_flag"] = active_gt_sched.astype(int)
    surv["effective_active_minutes"] = np.where(
        active_gt_sched, surv["scheduled_minutes"], surv["active_minutes"]
    )
    surv["zero_effort_flag"] = (surv["effective_active_minutes"].fillna(0.0) <= 0.0).astype(int)
    surv["has_evidence"] = (surv["effective_active_minutes"].notna() & (surv["effective_active_minutes"] > 0.0)).astype(int)

    surv.to_csv(out_clean / "surveys.csv", index=False)
    report["tables"]["surveys"] = {
        "rows_before": surv_raw_rows,
        "rows_after": len(surv),
        "duplicates_removed": n_dup,
        "negative_minutes_set_missing": neg_minutes,
        "indices_outside_0_1_set_missing": surv_oob,
        "active_gt_scheduled_flagged_and_capped": n_active_gt_sched,
        "zero_active_minutes_no_evidence": int((surv["effective_active_minutes"] == 0.0).sum()),
        "missing_active_minutes_no_evidence": int(surv["effective_active_minutes"].isna().sum()),
    }

    # 5. detector_outputs.csv
    det = pd.read_csv(data_path / "detector_outputs.csv", dtype=str, keep_default_na=False)
    det_raw_rows = len(det)
    det["survey_id"] = _clean_str_series(det["survey_id"], "upper")
    det["species_id"] = _clean_str_series(det["species_id"], "upper")
    det["reported_detection"], tf_mapped, invalid_det = _parse_bool01(det["reported_detection"])
    det["model_score"], pct_converted = _parse_numeric(det["model_score"], allow_percent=True)
    det["model_score"], score_oob = _clip_or_null_range(det["model_score"], low=0.0, high=1.0)
    det["event_count"], _ = _parse_numeric(det["event_count"])
    det["event_count"], neg_counts = _clip_or_null_range(det["event_count"], low=0.0)

    det, n_dup = _dedup_keep_most_complete(det, ["survey_id", "species_id"])
    det.to_csv(out_clean / "detector_outputs.csv", index=False)
    report["tables"]["detector_outputs"] = {
        "rows_before": det_raw_rows,
        "rows_after": len(det),
        "duplicates_removed": n_dup,
        "true_false_mapped_to_1_0": tf_mapped,
        "invalid_detection_set_missing": invalid_det,
        "percent_scores_converted_to_decimal": pct_converted,
        "scores_outside_0_1_set_missing": score_oob,
        "negative_event_counts_set_missing": neg_counts,
        "missing_reported_detection_kept_nan": int(det["reported_detection"].isna().sum()),
    }

    # 6. reference_occupancy.csv (CAL sites only)
    ref = pd.read_csv(data_path / "reference_occupancy.csv", dtype=str, keep_default_na=False)
    ref["site_id"] = _clean_str_series(ref["site_id"], "upper")
    ref["species_id"] = _clean_str_series(ref["species_id"], "upper")
    ref["wave"] = _clean_str_series(ref["wave"], "upper")
    ref["occupied"], _, _ = _parse_bool01(ref["occupied"])
    ref, n_dup = _dedup_keep_most_complete(ref, ["site_id", "species_id", "wave"])
    ref.to_csv(out_clean / "reference_occupancy.csv", index=False)

    cal_sites = sorted(ref["site_id"].unique().tolist())
    all_sites = sorted(sites["site_id"].unique().tolist())
    blind_sites = [s for s in all_sites if s not in set(cal_sites)]
    report["tables"]["reference_occupancy"] = {
        "rows_after": len(ref),
        "duplicates_removed": n_dup,
        "cal_sites_count": len(cal_sites),
        "blind_sites_count": len(blind_sites),
    }

    report["notes"] = [
        "Missing reported_detection values remain NaN (never imputed as 0).",
        "Surveys with active_minutes == 0 or NaN have has_evidence = 0 (zero active minutes gives no evidence).",
        "Surveys with active_minutes > scheduled_minutes are flagged (active_gt_scheduled_flag=1) and effective_active_minutes is capped at scheduled_minutes.",
    ]

    (out_dir / "cleaning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = ["# Ghost Population — Step 1 Cleaning Report", ""]
    for tname, tinfo in report["tables"].items():
        md_lines.append(f"## {tname}")
        for k, v in tinfo.items():
            md_lines.append(f"- **{k}:** `{v}`")
        md_lines.append("")
    md_lines.append("## Handling Rules")
    for note in report["notes"]:
        md_lines.append(f"- {note}")
    (out_dir / "cleaning_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    return report


if __name__ == "__main__":
    res = clean_all_data()
    print(json.dumps(res, indent=2))
