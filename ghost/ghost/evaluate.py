"""Steps 3 & 4: Grouped Cross-Validation over held-out CAL sites vs. naive baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from ghost.model import (
    MultiSeasonOccupancyModel,
    build_habitat_panel,
    build_survey_feature_table,
    load_cleaned_tables,
)


def _calibration_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> Tuple[float, list]:
    """Compute Expected Calibration Error (ECE) and bin summaries."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mean_p = float(y_prob[mask].mean())
        frac_pos = float(y_true[mask].mean())
        ece += (cnt / n) * abs(mean_p - frac_pos)
        bins.append({
            "bin": f"[{lo:.1f}, {hi:.1f}]",
            "count": cnt,
            "mean_pred": round(mean_p, 4),
            "frac_occupied": round(frac_pos, 4),
        })
    return round(float(ece), 5), bins


def run_grouped_cv(
    cleaned_dir: str | Path = "ghost/cleaned",
    outputs_dir: str | Path = "ghost/outputs",
    n_splits: int = 5,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Hold out whole CAL sites with GroupKFold and compare model vs naive 'detected = present'."""
    tables = load_cleaned_tables(cleaned_dir)
    surv_df = build_survey_feature_table(tables)
    panel_df = build_habitat_panel(tables)
    ref_df = tables["reference"]

    cal_sites = sorted(ref_df["site_id"].unique().tolist())
    cal_panel = panel_df[panel_df["site_id"].isin(set(cal_sites))].merge(
        ref_df, on=["site_id", "species_id", "wave"], how="inner"
    ).sort_values(["site_id", "species_id", "wave_idx"]).reset_index(drop=True)

    gkf = GroupKFold(n_splits=n_splits)
    oof_frames = []
    loss_records = []

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(cal_panel, groups=cal_panel["site_id"]), start=1):
        train_sites = sorted(cal_panel.iloc[tr_idx]["site_id"].unique().tolist())
        val_sites = sorted(cal_panel.iloc[va_idx]["site_id"].unique().tolist())

        model = MultiSeasonOccupancyModel.fit(surv_df, panel_df, ref_df, train_sites)
        preds = model.predict_forward_backward(surv_df, panel_df, target_sites=val_sites)
        fold_loss_probs = preds.attrs["loss_probs"]
        preds = preds.merge(ref_df, on=["site_id", "species_id", "wave"], how="left")
        preds["fold"] = fold_idx
        oof_frames.append(preds)

        # Collect OOF loss predictions vs true (W0=1 and W3=0)
        val_ref = ref_df[ref_df["site_id"].isin(set(val_sites))]
        w0 = val_ref[val_ref["wave"] == "W0"].set_index(["site_id", "species_id"])["occupied"]
        w3 = val_ref[val_ref["wave"] == "W3"].set_index(["site_id", "species_id"])["occupied"]
        for (sid, spid), lp in fold_loss_probs.items():
            true_loss = int((w0.loc[(sid, spid)] == 1) and (w3.loc[(sid, spid)] == 0))
            loss_records.append({
                "site_id": sid,
                "species_id": spid,
                "loss_probability": lp,
                "true_loss": true_loss,
            })

    oof_df = pd.concat(oof_frames, ignore_index=True)
    oof_loss_df = pd.DataFrame(loss_records)

    # Naive baseline: detected = present (1.0 if n_detections > 0 else 0.0)
    oof_df["naive_prob"] = (oof_df["n_detections"] > 0).astype(float)

    y_true = oof_df["occupied"].to_numpy(dtype=int)
    y_model = oof_df["probability"].to_numpy(dtype=float)
    y_naive = oof_df["naive_prob"].to_numpy(dtype=float)

    model_ece, model_bins = _calibration_bins(y_true, y_model)
    naive_ece, naive_bins = _calibration_bins(y_true, y_naive)

    metrics = {
        "cv_folds": n_splits,
        "cal_sites_evaluated": len(cal_sites),
        "total_cal_site_species_waves": len(oof_df),
        "model": {
            "brier_score": round(float(brier_score_loss(y_true, y_model)), 5),
            "auroc": round(float(roc_auc_score(y_true, y_model)), 5),
            "ece": model_ece,
            "calibration_bins": model_bins,
        },
        "naive_detected_eq_present": {
            "brier_score": round(float(brier_score_loss(y_true, y_naive)), 5),
            "auroc": round(float(roc_auc_score(y_true, y_naive)), 5),
            "ece": naive_ece,
            "calibration_bins": naive_bins,
        },
        "loss_cv": {
            "brier_score": round(float(brier_score_loss(oof_loss_df["true_loss"], oof_loss_df["loss_probability"])), 5),
            "auroc": round(float(roc_auc_score(oof_loss_df["true_loss"], oof_loss_df["loss_probability"])), 5),
            "true_loss_rate": round(float(oof_loss_df["true_loss"].mean()), 5),
        },
    }

    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cv_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics, oof_df, oof_loss_df


if __name__ == "__main__":
    m, _, _ = run_grouped_cv()
    print(json.dumps(m, indent=2))
