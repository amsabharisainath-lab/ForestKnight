"""Step 2: Multi-season occupancy model with false positives and Forward-Backward inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

WAVES = ["W0", "W1", "W2", "W3"]

DET_NUM_COLS = [
    "suitability",
    "effort_ratio",
    "noise_index",
    "obstruction_index",
    "rain_index",
]
DET_CAT_COLS = ["species_id", "modality", "firmware", "time_of_day"]

HAB_NUM_COLS = [
    "canopy_fraction",
    "fragmentation",
    "disturbance_index",
    "water_availability",
    "elevation_m",
    "initial_isolation",
    "d_canopy",
    "d_frag",
    "d_disturb",
    "d_water",
]
HAB_CAT_COLS = ["species_id"]


def _make_logreg_pipeline(num_cols: List[str], cat_cols: List[str], c_reg: float = 1.0) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]),
                cat_cols,
            ),
        ]
    )
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=c_reg, max_iter=1000))])


def load_cleaned_tables(cleaned_dir: str | Path = "ghost/cleaned") -> Dict[str, pd.DataFrame]:
    d = Path(cleaned_dir)
    return {
        "sites": pd.read_csv(d / "sites.csv"),
        "species": pd.read_csv(d / "species.csv"),
        "habitat": pd.read_csv(d / "habitat_by_wave.csv"),
        "surveys": pd.read_csv(d / "surveys.csv"),
        "detector": pd.read_csv(d / "detector_outputs.csv"),
        "reference": pd.read_csv(d / "reference_occupancy.csv"),
    }


def build_survey_feature_table(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join detector_outputs, surveys, and species to create detection covariates."""
    det = tables["detector"]
    surv = tables["surveys"]
    sp = tables["species"]

    df = det.merge(surv, on="survey_id", how="inner").merge(sp, on="species_id", how="left")
    df["suitability"] = np.where(
        df["modality"] == "audio", df["audio_suitability"], df["camera_suitability"]
    )
    sched = df["scheduled_minutes"].replace(0.0, np.nan)
    df["effort_ratio"] = (df["effective_active_minutes"] / sched).clip(0.0, 1.0)
    return df


def build_habitat_panel(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build (site_id, species_id, wave) panel with habitat & wave-over-wave deltas."""
    sites = tables["sites"]
    species = tables["species"]
    hab = tables["habitat"].copy()

    wave_order = {w: i for i, w in enumerate(WAVES)}
    hab["wave_idx"] = hab["wave"].map(wave_order)
    hab = hab.sort_values(["site_id", "wave_idx"]).reset_index(drop=True)

    for col, dcol in [
        ("canopy_fraction", "d_canopy"),
        ("fragmentation", "d_frag"),
        ("disturbance_index", "d_disturb"),
        ("water_availability", "d_water"),
    ]:
        hab[dcol] = hab.groupby("site_id")[col].diff().fillna(0.0)

    hab = hab.merge(sites[["site_id", "region", "elevation_m", "initial_isolation", "audit_cost"]], on="site_id", how="left")

    # Cross join with species
    sp_keys = species[["species_id"]].copy()
    hab["_k"] = 1
    sp_keys["_k"] = 1
    panel = hab.merge(sp_keys, on="_k").drop(columns=["_k"])
    return panel


@dataclass
class MultiSeasonOccupancyModel:
    p11_model: Pipeline
    p10_model: Pipeline
    psi0_model: Pipeline
    gamma_model: Pipeline
    phi_model: Pipeline

    @classmethod
    def fit(
        cls,
        survey_df: pd.DataFrame,
        panel_df: pd.DataFrame,
        ref_df: pd.DataFrame,
        train_sites: List[str],
    ) -> "MultiSeasonOccupancyModel":
        """Fit detection (p11, p10) and occupancy/transition (psi0, gamma, phi) on train_sites."""
        train_set = set(train_sites)
        ref_train = ref_df[ref_df["site_id"].isin(train_set)].copy()

        # 1. Detection models on valid evidence surveys only
        det_train = survey_df[
            survey_df["site_id"].isin(train_set)
            & (survey_df["has_evidence"] == 1)
            & survey_df["reported_detection"].notna()
        ].merge(ref_train, on=["site_id", "species_id", "wave"], how="inner")

        pos_det = det_train[det_train["occupied"] == 1]
        neg_det = det_train[det_train["occupied"] == 0]

        p11_model = _make_logreg_pipeline(DET_NUM_COLS, DET_CAT_COLS, c_reg=1.0)
        p11_model.fit(pos_det[DET_NUM_COLS + DET_CAT_COLS], pos_det["reported_detection"].astype(int))

        p10_model = _make_logreg_pipeline(DET_NUM_COLS, DET_CAT_COLS, c_reg=1.0)
        p10_model.fit(neg_det[DET_NUM_COLS + DET_CAT_COLS], neg_det["reported_detection"].astype(int))

        # 2. Initial occupancy (W0) & transitions (W0->W1, W1->W2, W2->W3)
        occ_panel = panel_df[panel_df["site_id"].isin(train_set)].merge(
            ref_train, on=["site_id", "species_id", "wave"], how="inner"
        ).sort_values(["site_id", "species_id", "wave_idx"])

        w0_df = occ_panel[occ_panel["wave"] == "W0"]
        psi0_model = _make_logreg_pipeline(HAB_NUM_COLS, HAB_CAT_COLS, c_reg=1.0)
        psi0_model.fit(w0_df[HAB_NUM_COLS + HAB_CAT_COLS], w0_df["occupied"].astype(int))

        occ_panel["prev_occupied"] = occ_panel.groupby(["site_id", "species_id"])["occupied"].shift(1)
        trans_df = occ_panel[occ_panel["wave_idx"] > 0].copy()

        col_df = trans_df[trans_df["prev_occupied"] == 0]
        gamma_model = _make_logreg_pipeline(HAB_NUM_COLS, HAB_CAT_COLS, c_reg=0.5)
        gamma_model.fit(col_df[HAB_NUM_COLS + HAB_CAT_COLS], col_df["occupied"].astype(int))

        per_df = trans_df[trans_df["prev_occupied"] == 1]
        phi_model = _make_logreg_pipeline(HAB_NUM_COLS, HAB_CAT_COLS, c_reg=0.5)
        phi_model.fit(per_df[HAB_NUM_COLS + HAB_CAT_COLS], per_df["occupied"].astype(int))

        return cls(
            p11_model=p11_model,
            p10_model=p10_model,
            psi0_model=psi0_model,
            gamma_model=gamma_model,
            phi_model=phi_model,
        )

    def predict_forward_backward(
        self,
        survey_df: pd.DataFrame,
        panel_df: pd.DataFrame,
        target_sites: List[str] | None = None,
    ) -> pd.DataFrame:
        """Run Forward-Backward over W0-W3 for every (site, species, wave)."""
        pan = panel_df if target_sites is None else panel_df[panel_df["site_id"].isin(set(target_sites))].copy()
        pan = pan.sort_values(["site_id", "species_id", "wave_idx"]).reset_index(drop=True)

        # Prior & transition probabilities
        pan["psi0_p"] = np.clip(self.psi0_model.predict_proba(pan[HAB_NUM_COLS + HAB_CAT_COLS])[:, 1], 1e-4, 1 - 1e-4)
        pan["gamma_p"] = np.clip(self.gamma_model.predict_proba(pan[HAB_NUM_COLS + HAB_CAT_COLS])[:, 1], 1e-4, 1 - 1e-4)
        pan["phi_p"] = np.clip(self.phi_model.predict_proba(pan[HAB_NUM_COLS + HAB_CAT_COLS])[:, 1], 1e-4, 1 - 1e-4)

        # Emission log-likelihoods from valid surveys
        ev = survey_df[
            (survey_df["has_evidence"] == 1) & survey_df["reported_detection"].notna()
        ].copy()
        if target_sites is not None:
            ev = ev[ev["site_id"].isin(set(target_sites))].copy()

        p11 = np.clip(self.p11_model.predict_proba(ev[DET_NUM_COLS + DET_CAT_COLS])[:, 1], 1e-4, 1 - 1e-4)
        p10 = np.clip(self.p10_model.predict_proba(ev[DET_NUM_COLS + DET_CAT_COLS])[:, 1], 1e-4, 1 - 1e-4)
        y = ev["reported_detection"].to_numpy(dtype=float)

        ev["ll_1"] = y * np.log(p11) + (1.0 - y) * np.log(1.0 - p11)
        ev["ll_0"] = y * np.log(p10) + (1.0 - y) * np.log(1.0 - p10)
        ev["p11"] = p11
        ev["p10"] = p10

        agg_ll = (
            ev.groupby(["site_id", "species_id", "wave"], as_index=False)
            .agg(
                ll_1=("ll_1", "sum"),
                ll_0=("ll_0", "sum"),
                n_valid_surveys=("reported_detection", "count"),
                n_detections=("reported_detection", "sum"),
                mean_p11=("p11", "mean"),
                mean_p10=("p10", "mean"),
            )
        )

        pan = pan.merge(agg_ll, on=["site_id", "species_id", "wave"], how="left")
        pan["ll_1"] = pan["ll_1"].fillna(0.0)
        pan["ll_0"] = pan["ll_0"].fillna(0.0)
        pan["n_valid_surveys"] = pan["n_valid_surveys"].fillna(0).astype(int)
        pan["n_detections"] = pan["n_detections"].fillna(0).astype(int)

        # Vectorized Forward-Backward over W0..W3 for all (site_id, species_id) chains
        n_total = len(pan)
        if n_total % 4 != 0:
            raise ValueError(f"Expected 4 waves per (site, species), got {n_total} rows.")
        N = n_total // 4

        ll0 = pan["ll_0"].to_numpy().reshape(N, 4)
        ll1 = pan["ll_1"].to_numpy().reshape(N, 4)
        m_ll = np.maximum(ll0, ll1)
        em = np.stack([np.exp(ll0 - m_ll), np.exp(ll1 - m_ll)], axis=-1)  # (N, 4, 2)

        psi0 = pan["psi0_p"].to_numpy().reshape(N, 4)[:, 0]  # (N,)
        gam = pan["gamma_p"].to_numpy().reshape(N, 4)        # (N, 4)
        phi = pan["phi_p"].to_numpy().reshape(N, 4)          # (N, 4)

        # Transition matrices A[:, t, prev_state, next_state]
        A = np.zeros((N, 4, 2, 2), dtype=float)
        A[:, :, 0, 0] = 1.0 - gam
        A[:, :, 0, 1] = gam
        A[:, :, 1, 0] = 1.0 - phi
        A[:, :, 1, 1] = phi

        alpha = np.zeros((N, 4, 2), dtype=float)
        alpha[:, 0, 0] = (1.0 - psi0) * em[:, 0, 0]
        alpha[:, 0, 1] = psi0 * em[:, 0, 1]
        alpha[:, 0, :] /= np.maximum(alpha[:, 0, :].sum(axis=1, keepdims=True), 1e-15)
        for t in range(1, 4):
            alpha[:, t, :] = np.einsum("ni,nij->nj", alpha[:, t - 1, :], A[:, t, :, :]) * em[:, t, :]
            alpha[:, t, :] /= np.maximum(alpha[:, t, :].sum(axis=1, keepdims=True), 1e-15)

        beta = np.ones((N, 4, 2), dtype=float)
        for t in range(2, -1, -1):
            beta[:, t, :] = np.einsum("nij,nj->ni", A[:, t + 1, :, :], em[:, t + 1, :] * beta[:, t + 1, :])
            beta[:, t, :] /= np.maximum(beta[:, t, :].sum(axis=1, keepdims=True), 1e-15)

        gamma_post = alpha * beta
        gamma_post /= np.maximum(gamma_post.sum(axis=2, keepdims=True), 1e-15)
        post_probs = gamma_post[:, :, 1].reshape(-1)

        # Exact joint P(z_W0=1 and z_W3=0 | Y) = P(z_W0=1 | Y) * P(z_W3=0 | z_W0=1, Y_W1..W3)
        cond = np.zeros((N, 2), dtype=float)
        cond[:, 1] = 1.0
        for t in range(1, 4):
            cond = np.einsum("ni,nij->nj", cond, A[:, t, :, :]) * em[:, t, :]
            cond /= np.maximum(cond.sum(axis=1, keepdims=True), 1e-15)
        loss_vec = np.clip(gamma_post[:, 0, 1] * cond[:, 0], 0.0, 1.0)

        chain_keys = list(zip(pan["site_id"].to_numpy().reshape(N, 4)[:, 0], pan["species_id"].to_numpy().reshape(N, 4)[:, 0]))
        loss_probs = {k: float(v) for k, v in zip(chain_keys, loss_vec)}

        pan["probability"] = np.round(post_probs, 6)
        pan.attrs["loss_probs"] = loss_probs
        return pan


if __name__ == "__main__":
    tables = load_cleaned_tables()
    surv_df = build_survey_feature_table(tables)
    panel_df = build_habitat_panel(tables)
    cal_sites = sorted(tables["reference"]["site_id"].unique().tolist())

    model = MultiSeasonOccupancyModel.fit(surv_df, panel_df, tables["reference"], cal_sites)
    preds = model.predict_forward_backward(surv_df, panel_df)

    # Summary check
    ev = surv_df[(surv_df["has_evidence"] == 1) & surv_df["reported_detection"].notna()].merge(
        tables["reference"], on=["site_id", "species_id", "wave"], how="inner"
    )
    p11_cal = model.p11_model.predict_proba(ev[ev["occupied"] == 1][DET_NUM_COLS + DET_CAT_COLS])[:, 1]
    p10_cal = model.p10_model.predict_proba(ev[ev["occupied"] == 0][DET_NUM_COLS + DET_CAT_COLS])[:, 1]
    print(f"CAL surveys with evidence: {len(ev)} (occupied=1: {(ev['occupied']==1).sum()}, occupied=0: {(ev['occupied']==0).sum()})")
    print(f"Mean learned p11 (true-positive det prob):  {p11_cal.mean():.4f}")
    print(f"Mean learned p10 (false-positive det prob): {p10_cal.mean():.4f}")
    print(f"Forward-backward predictions rows: {len(preds)} (sites={preds['site_id'].nunique()}, species={preds['species_id'].nunique()}, waves={preds['wave'].nunique()})")
    print("Mean predicted occupancy by wave:")
    print(preds.groupby("wave")["probability"].mean().round(4).to_dict())
