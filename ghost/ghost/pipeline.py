"""Steps 5 & 6: Losses, CAL-calibrated cut-offs, bootstrap uncertainty, and priority ranking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from ghost.evaluate import run_grouped_cv
from ghost.model import (
    MultiSeasonOccupancyModel,
    build_habitat_panel,
    build_survey_feature_table,
    load_cleaned_tables,
)


def _calibrate_loss_cutoffs(oof_loss_df: pd.DataFrame) -> Tuple[float, float]:
    """Set high_cut and low_cut on CAL out-of-fold predictions only."""
    y = oof_loss_df["true_loss"].to_numpy(dtype=int)
    p = oof_loss_df["loss_probability"].to_numpy(dtype=float)

    # High cut-off: lowest threshold achieving >= 0.75 precision (fallback F1-best)
    high_cut = 0.60
    best_f1 = -1.0
    f1_cut = 0.50
    for t in np.linspace(0.35, 0.85, 51):
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec) / max(1e-9, prec + rec)
        if f1 > best_f1:
            best_f1 = f1
            f1_cut = float(t)
        if prec >= 0.75 and tp >= 5:
            high_cut = float(t)
            break
    else:
        high_cut = f1_cut

    # Low cut-off: highest threshold in [0.05, 0.35] where false-negative rate <= 0.10
    low_cut = 0.20
    for t in np.linspace(0.35, 0.05, 31):
        neg = p <= t
        if neg.sum() == 0:
            continue
        fn_rate = float((y[neg] == 1).mean())
        if fn_rate <= 0.10:
            low_cut = float(t)
            break

    return round(high_cut, 3), round(low_cut, 3)


def _bootstrap_occupancy(
    surv_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    cal_sites: List[str],
    n_boot: int = 30,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bootstrap over CAL sites to compute 5%-95% occupancy intervals and loss std."""
    rng = np.random.default_rng(seed)
    n_rows = len(panel_df)
    n_chains = n_rows // 4

    boot_occ = np.zeros((n_boot, n_rows), dtype=float)
    boot_loss = np.zeros((n_boot, n_chains), dtype=float)

    # Pre-index by site_id for fast resampling
    surv_by_site = {s: g for s, g in surv_df[surv_df["site_id"].isin(set(cal_sites))].groupby("site_id")}
    pan_by_site = {s: g for s, g in panel_df[panel_df["site_id"].isin(set(cal_sites))].groupby("site_id")}
    ref_by_site = {s: g for s, g in ref_df.groupby("site_id")}

    for b in range(n_boot):
        drawn = rng.choice(cal_sites, size=len(cal_sites), replace=True)
        b_surv_list, b_pan_list, b_ref_list, b_site_ids = [], [], [], []
        for idx_s, sid in enumerate(drawn):
            bsid = f"{sid}__B{idx_s}"
            b_site_ids.append(bsid)
            if sid in surv_by_site:
                gs = surv_by_site[sid].copy()
                gs["site_id"] = bsid
                b_surv_list.append(gs)
            gp = pan_by_site[sid].copy()
            gp["site_id"] = bsid
            b_pan_list.append(gp)
            gr = ref_by_site[sid].copy()
            gr["site_id"] = bsid
            b_ref_list.append(gr)

        b_surv = pd.concat(b_surv_list, ignore_index=True)
        b_pan = pd.concat(b_pan_list, ignore_index=True)
        b_ref = pd.concat(b_ref_list, ignore_index=True)

        m_b = MultiSeasonOccupancyModel.fit(b_surv, b_pan, b_ref, b_site_ids)
        p_b = m_b.predict_forward_backward(surv_df, panel_df)
        boot_occ[b] = p_b["probability"].to_numpy()
        lp_dict = p_b.attrs["loss_probs"]
        chain_keys = list(
            zip(
                p_b["site_id"].to_numpy().reshape(n_chains, 4)[:, 0],
                p_b["species_id"].to_numpy().reshape(n_chains, 4)[:, 0],
            )
        )
        boot_loss[b] = [lp_dict[k] for k in chain_keys]

    occ_low = np.percentile(boot_occ, 5, axis=0)
    occ_high = np.percentile(boot_occ, 95, axis=0)
    loss_low = np.percentile(boot_loss, 5, axis=0)
    loss_high = np.percentile(boot_loss, 95, axis=0)
    return occ_low, occ_high, loss_low, loss_high


def run_full_ghost_pipeline(
    cleaned_dir: str | Path = "ghost/cleaned",
    outputs_dir: str | Path = "ghost/outputs",
    n_boot: int = 30,
) -> Dict[str, Any]:
    """Run CV, full CAL fit, bootstrap uncertainty, losses, and site priority ranking."""
    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Grouped CV on CAL sites
    cv_metrics, _, oof_loss_df = run_grouped_cv(cleaned_dir=cleaned_dir, outputs_dir=out_dir)
    high_cut, low_cut = _calibrate_loss_cutoffs(oof_loss_df)

    # 2. Fit full model on all 60 CAL sites
    tables = load_cleaned_tables(cleaned_dir)
    surv_df = build_survey_feature_table(tables)
    panel_df = build_habitat_panel(tables)
    ref_df = tables["reference"]
    sites_df = tables["sites"]
    species_df = tables["species"]

    cal_sites = sorted(ref_df["site_id"].unique().tolist())
    full_model = MultiSeasonOccupancyModel.fit(surv_df, panel_df, ref_df, cal_sites)
    preds = full_model.predict_forward_backward(surv_df, panel_df)
    loss_probs = preds.attrs["loss_probs"]

    # 3. Bootstrap uncertainty over CAL sites
    occ_low, occ_high, loss_low, loss_high = _bootstrap_occupancy(
        surv_df, panel_df, ref_df, cal_sites, n_boot=n_boot, seed=42
    )
    preds["low"] = np.round(occ_low, 6)
    preds["high"] = np.round(occ_high, 6)

    occ_out = preds[["site_id", "species_id", "wave", "probability", "low", "high"]].copy()
    occ_out.to_csv(out_dir / "occupancy.csv", index=False)

    # 4. Build losses.csv with main_reasons
    ev_valid = surv_df[(surv_df["has_evidence"] == 1) & surv_df["reported_detection"].notna()].copy()
    obs_wave = (
        ev_valid.groupby(["site_id", "species_id", "wave"], as_index=False)
        .agg(
            mean_effort=("effort_ratio", "mean"),
            mean_noise=("noise_index", "mean"),
            mean_rain=("rain_index", "mean"),
            mean_obstr=("obstruction_index", "mean"),
            det_sum=("reported_detection", "sum"),
        )
    )
    preds_w = preds.merge(obs_wave, on=["site_id", "species_id", "wave"], how="left")
    w0_tbl = preds_w[preds_w["wave"] == "W0"].set_index(["site_id", "species_id"])
    w3_tbl = preds_w[preds_w["wave"] == "W3"].set_index(["site_id", "species_id"])

    loss_rows = []
    n_chains = len(preds) // 4
    chain_keys = list(
        zip(
            preds["site_id"].to_numpy().reshape(n_chains, 4)[:, 0],
            preds["species_id"].to_numpy().reshape(n_chains, 4)[:, 0],
        )
    )
    for idx_c, (sid, spid) in enumerate(chain_keys):
        lp = loss_probs[(sid, spid)]
        r0 = w0_tbl.loc[(sid, spid)]
        r3 = w3_tbl.loc[(sid, spid)]

        d_canopy = float(r3["canopy_fraction"] - r0["canopy_fraction"]) if pd.notna(r3["canopy_fraction"]) and pd.notna(r0["canopy_fraction"]) else 0.0
        d_disturb = float(r3["disturbance_index"] - r0["disturbance_index"]) if pd.notna(r3["disturbance_index"]) and pd.notna(r0["disturbance_index"]) else 0.0
        d_effort = float(r3["mean_effort"] - r0["mean_effort"]) if pd.notna(r3["mean_effort"]) and pd.notna(r0["mean_effort"]) else 0.0
        d_p11 = float(r3["mean_p11"] - r0["mean_p11"]) if pd.notna(r3["mean_p11"]) and pd.notna(r0["mean_p11"]) else 0.0
        det0 = int(r0["det_sum"]) if pd.notna(r0["det_sum"]) else 0
        det3 = int(r3["det_sum"]) if pd.notna(r3["det_sum"]) else 0

        obs_drop = (det3 < det0) or (d_p11 < -0.02) or (d_effort < -0.10)

        if lp >= high_cut:
            label = "likely real loss"
        elif lp <= low_cut and obs_drop:
            label = "misleading (observation change)"
        else:
            label = "uncertain"

        reasons = []
        if abs(d_canopy) >= 0.05:
            reasons.append(f"canopy {d_canopy:+.2f}")
        if abs(d_disturb) >= 0.05:
            reasons.append(f"disturbance {d_disturb:+.2f}")
        if abs(d_effort) >= 0.05:
            reasons.append(f"effort {d_effort:+.2f}")
        if abs(d_p11) >= 0.02:
            reasons.append(f"det_prob_p11 {d_p11:+.2f}")
        if det0 != det3:
            reasons.append(f"raw_detections {det0}->{det3}")
        if not reasons:
            reasons.append(f"W0_occ={r0['probability']:.2f}, W3_occ={r3['probability']:.2f}")

        loss_rows.append({
            "site_id": sid,
            "species_id": spid,
            "loss_probability": round(lp, 6),
            "loss_low": round(float(loss_low[idx_c]), 6),
            "loss_high": round(float(loss_high[idx_c]), 6),
            "label": label,
            "main_reasons": "; ".join(reasons[:3]),
        })

    losses_full = pd.DataFrame(loss_rows)
    losses_out = losses_full[["site_id", "species_id", "loss_probability", "label", "main_reasons"]]
    losses_out.to_csv(out_dir / "losses.csv", index=False)

    # 5. Rank priority sites (site_priority.csv: site_id, region, priority, audit_cost)
    w3_unc = preds[preds["wave"] == "W3"][["site_id", "species_id", "low", "high"]].copy()
    w3_unc["ci_width"] = w3_unc["high"] - w3_unc["low"]

    sp_w = species_df.set_index("species_id")["conservation_weight"].to_dict()
    merged_p = losses_full.merge(w3_unc, on=["site_id", "species_id"], how="left")
    merged_p["cons_w"] = merged_p["species_id"].map(sp_w).fillna(1.0)
    merged_p["weighted_risk"] = merged_p["cons_w"] * (merged_p["loss_probability"] + 0.5 * merged_p["ci_width"])

    site_scores = merged_p.groupby("site_id", as_index=False)["weighted_risk"].sum()
    prio_df = sites_df[["site_id", "region", "audit_cost"]].merge(site_scores, on="site_id", how="left")
    prio_df["priority"] = np.round(prio_df["weighted_risk"] / np.maximum(prio_df["audit_cost"], 1.0), 4)
    prio_df = prio_df.sort_values("priority", ascending=False).reset_index(drop=True)
    prio_out = prio_df[["site_id", "region", "priority", "audit_cost"]]
    prio_out.to_csv(out_dir / "site_priority.csv", index=False)

    summary = {
        "cv_metrics": cv_metrics,
        "loss_cutoffs_from_cal": {"high_cut": high_cut, "low_cut": low_cut},
        "label_counts": losses_out["label"].value_counts().to_dict(),
        "occupancy_rows": len(occ_out),
        "losses_rows": len(losses_out),
        "priority_sites_rows": len(prio_out),
        "top_5_priority_sites": prio_out.head(5).to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_full_ghost_pipeline()
    print(json.dumps(res, indent=2))
