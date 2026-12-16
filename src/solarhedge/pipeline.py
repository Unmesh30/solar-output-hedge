"""Fit, simulate and validate the plant and one regional index together (M1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from solarhedge import validation, volume


@dataclass
class JointVolume:
    """Plant and index volume models with their joint simulations and history.

    ``sim_*`` come from the monthly block bootstrap (main model); ``sim_*_ar`` from
    the AR(p) comparison model, if it was run. All arrays are paths x 12, kWh/kWp.
    """

    plant: volume.VolumeModel
    index: volume.VolumeModel
    sim_plant: np.ndarray
    sim_index: np.ndarray
    hist_plant: pd.DataFrame  # years x months, kWh/kWp
    hist_index: pd.DataFrame
    fit_plant: list[dict[str, Any]]
    fit_index: list[dict[str, Any]]
    eligible_blocks: list[int]
    sim_plant_ar: np.ndarray | None = None
    sim_index_ar: np.ndarray | None = None
    fit_plant_ar: list[dict[str, Any]] = field(default_factory=list)
    fit_index_ar: list[dict[str, Any]] = field(default_factory=list)

    @property
    def failed_months(self) -> dict[str, list[int]]:
        """Calendar months failing the KS check, per series (main model)."""
        return {
            "plant": [r["month"] for r in self.fit_plant if not r["pass"]],
            "index": [r["month"] for r in self.fit_index if not r["pass"]],
        }


def fit_joint(
    daily: pd.DataFrame,
    plant: str,
    index_sites: list[str],
    cfg: dict[str, Any],
    with_ar: bool = False,
) -> JointVolume:
    """Fit M1 to the plant and to the equal-weight index of ``index_sites``, simulate.

    The block bootstrap is always run; the AR comparison only if ``with_ar``.
    """
    vm, sim, val = cfg["volume_model"], cfg["simulation"], cfg["validation"]
    index_daily = volume.regional_index(daily, index_sites)
    m_plant = volume.fit_volume_model("plant", daily[plant], vm)
    m_index = volume.fit_volume_model("index", index_daily, vm)
    monthly, eligible = volume.simulate_monthly_blocks(
        [m_plant, m_index],
        sim["n_paths"],
        sim["seed"],
        sim["block_half_window_days"],
        sim.get("block_season_bounded", False),
    )
    hist_plant = volume.historical_monthly(daily[plant])
    hist_index = volume.historical_monthly(index_daily)
    q, alpha = val["quantiles"], val["ks_alpha"]
    jv = JointVolume(
        plant=m_plant,
        index=m_index,
        sim_plant=monthly[0],
        sim_index=monthly[1],
        hist_plant=hist_plant,
        hist_index=hist_index,
        fit_plant=validation.monthly_fit(hist_plant, monthly[0], q, alpha),
        fit_index=validation.monthly_fit(hist_index, monthly[1], q, alpha),
        eligible_blocks=eligible,
    )
    if with_ar:
        ar = volume.simulate_monthly_ar(
            [m_plant, m_index], sim["n_paths"], sim["seed"], sim["burn_in_days"]
        )
        jv.sim_plant_ar, jv.sim_index_ar = ar[0], ar[1]
        jv.fit_plant_ar = validation.monthly_fit(hist_plant, ar[0], q, alpha)
        jv.fit_index_ar = validation.monthly_fit(hist_index, ar[1], q, alpha)
    return jv


def model_summary(model: volume.VolumeModel, acf_lags: int = 30) -> dict[str, Any]:
    """Parameters and diagnostics of a fitted volume model."""
    resid = model.residuals
    valid = resid.dropna()
    p = len(model.ar_coef)
    doy = np.arange(1, volume.DAYS + 1)
    annual_z = model.z.groupby(model.z.index.year).mean()
    trend = stats.linregress(annual_z.index.to_numpy(), annual_z.to_numpy())
    return {
        "envelope_kwh_per_kwp": {
            "min": float(model.envelope.min()),
            "max": float(model.envelope.max()),
        },
        "harmonics_mean": model.n_harm_mean,
        "harmonics_variance": model.n_harm_var,
        "harmonic_bic": {
            part: {str(k): float(v) for k, v in bic.items()}
            for part, bic in model.harmonic_bic.items()
        },
        "mean_coef": model.mean_coef.tolist(),
        "var_coef": model.var_coef.tolist(),
        "sigma_range": [float(model.sigma(doy).min()), float(model.sigma(doy).max())],
        "var_floor_days": model.var_floor_days,
        "z_by_month": volume.z_level_by_month(model.z),
        "acf_z": validation.residual_acf(model.z, acf_lags).tolist(),
        # Year-on-year drift in the standardised series; the model assumes none.
        "trend_annual_mean_z_per_decade": float(trend.slope * 10),
        "trend_p_value": float(trend.pvalue),
        "ar_comparison": {
            "order": p,
            "coef": model.ar_coef.tolist(),
            "bic": {str(k): float(v) for k, v in model.bic.items()},
            "n_residual_days": int(len(valid)),
            "acf_residuals": validation.residual_acf(resid, acf_lags).tolist(),
            "ljung_box_residuals": [validation.ljung_box(resid, lag, p) for lag in (10, 20)],
            "ljung_box_squared_residuals": [
                validation.ljung_box(resid**2, lag, 0) for lag in (10, 20)
            ],
        },
    }


def with_window(cfg: dict[str, Any], half_window: int, season_bounded: bool) -> dict[str, Any]:
    """Copy of the model configuration with a different block window."""
    out = {**cfg, "simulation": dict(cfg["simulation"])}
    out["simulation"]["block_half_window_days"] = half_window
    out["simulation"]["block_season_bounded"] = season_bounded
    return out


def window_summary(jv: JointVolume) -> dict[str, Any]:
    """Validation summary used to compare block windows."""
    ratio_p = [r["sim_sd"] / r["hist_sd"] for r in jv.fit_plant]
    ratio_i = [r["sim_sd"] / r["hist_sd"] for r in jv.fit_index]
    return {
        "failed_months": jv.failed_months,
        "all_months_pass": not (jv.failed_months["plant"] or jv.failed_months["index"]),
        "min_ks_p": min(r["ks_p"] for r in jv.fit_plant + jv.fit_index),
        "sd_ratio_plant": ratio_p,
        "sd_ratio_index": ratio_i,
        "september_sd_ratio_index": ratio_i[8],
        "september_sd_ratio_plant": ratio_p[8],
        "max_abs_ratio_deviation_other_months": float(
            max(abs(r - 1.0) for k, r in enumerate(ratio_p + ratio_i) if k % 12 != 8)
        ),
        "min_eligible_blocks": int(min(jv.eligible_blocks)),
    }
