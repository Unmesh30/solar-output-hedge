"""M4: monthly revenue and capture prices of the 1 MWp plant on the price overlap.

Writes ``results/revenue_monthly.csv`` (one row per month, 2015-2023) and
``results/revenue.json`` (ticks per calendar month, annual summary, price-volume
correlations and the capture-price model used in M5).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from solarhedge import revenue, volume
from solarhedge.config import PROCESSED_DIR, RESULTS_DIR, load_config
from solarhedge.data import load_daily


def correlation(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Pearson and Spearman correlation with p-values."""
    pr, sr = stats.pearsonr(x, y), stats.spearmanr(x, y)
    return {
        "pearson": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
        "spearman": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
        "n": int(len(x)),
    }


def load_inputs(plant: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Hourly joint data, gap-filled monthly plant energy and monthly baseload price."""
    joint = pd.read_csv(PROCESSED_DIR / "joint_hourly.csv.gz", index_col=0, parse_dates=True)
    pv_monthly = pd.read_csv(PROCESSED_DIR / "pv_monthly.csv", index_col=0, parse_dates=True)
    prices_monthly = pd.read_csv(
        PROCESSED_DIR / "prices_monthly.csv", index_col=0, parse_dates=True
    )
    return joint, pv_monthly[plant], prices_monthly["baseload_eur_mwh"]


def main() -> None:
    data_cfg, cfg = load_config("data.yaml"), load_config("model.yaml")
    plant = data_cfg["plant"]["name"]
    size = cfg["contract"]["size_kwp"]
    joint, energy, baseload = load_inputs(plant)

    capture = revenue.monthly_capture(joint)["capture_eur_mwh"]
    rev = revenue.monthly_revenue(capture, energy, baseload, size)

    # Relative volume anomaly vs the 2005-2023 mean of the same calendar month, on the
    # model's calendar (29 February removed), as in the simulation.
    hist_plant = volume.historical_monthly(load_daily()[plant])
    means = hist_plant.mean().to_numpy()
    anom = revenue.relative_anomaly(hist_plant, means)
    anom_series = pd.Series(
        anom.ravel(),
        index=pd.to_datetime([f"{y}-{m:02d}-01" for y in hist_plant.index for m in range(1, 13)]),
    )
    rev["volume_anomaly"] = anom_series.reindex(rev.index)
    RESULTS_DIR.mkdir(exist_ok=True)
    rev.round(4).to_csv(RESULTS_DIR / "revenue_monthly.csv")

    tick = revenue.tick_by_month(rev)
    model = revenue.CaptureModel.fit(rev["capture_eur_mwh"], rev["volume_anomaly"])
    by_month = rev.groupby(rev.index.month)
    annual = rev.groupby(rev.index.year)
    hourly_prices = pd.read_csv(
        PROCESSED_DIR / "prices_hourly.csv.gz", index_col=0, parse_dates=True
    ).iloc[:, 0]
    local_year = hourly_prices.index.tz_convert("Europe/Rome").year
    annual_baseload = hourly_prices.groupby(local_year).mean()
    annual_capture = annual["revenue_eur"].sum() / annual["energy_kwh"].sum() * 1000.0

    out = {
        "size_kwp": size,
        "period": [str(rev.index.min().date()), str(rev.index.max().date())],
        "n_months": len(rev),
        "tick_eur_per_kwh_by_month": tick.round(6).tolist(),
        # Sensitivity: median of the 9 monthly capture prices per calendar month.
        "tick_median_eur_per_kwh_by_month": (by_month["capture_eur_mwh"].median() / 1000.0)
        .round(6)
        .tolist(),
        "by_calendar_month": {
            "mean_capture_eur_mwh": by_month["capture_eur_mwh"].mean().round(2).tolist(),
            "mean_baseload_eur_mwh": by_month["baseload_eur_mwh"].mean().round(2).tolist(),
            "mean_capture_ratio": by_month["capture_ratio"].mean().round(4).tolist(),
            "mean_revenue_eur": by_month["revenue_eur"].mean().round(0).tolist(),
        },
        "annual": {
            str(y): {
                "energy_mwh": round(float(annual["energy_kwh"].sum()[y]) / 1000.0, 1),
                "revenue_eur": round(float(annual["revenue_eur"].sum()[y]), 0),
                "capture_eur_mwh": round(float(annual_capture[y]), 2),
                "baseload_eur_mwh": round(float(annual_baseload[y]), 2),
                "capture_ratio": round(float(annual_capture[y] / annual_baseload[y]), 4),
            }
            for y in annual.groups
        },
        "overall_capture_ratio": float(
            rev["revenue_eur"].sum() / rev["energy_kwh"].sum() * 1000.0 / hourly_prices.mean()
        ),
        "correlation_volume_anomaly_vs": {
            "capture_price": correlation(rev["volume_anomaly"], rev["capture_eur_mwh"]),
            "capture_ratio": correlation(rev["volume_anomaly"], rev["capture_ratio"]),
            "baseload_price": correlation(rev["volume_anomaly"], rev["baseload_eur_mwh"]),
            "revenue": correlation(rev["volume_anomaly"], rev["revenue_eur"]),
        },
        "capture_model": {
            "description": "capture = calendar-month mean + beta x volume anomaly + residual",
            "alpha_eur_mwh": model.alpha.round(2).tolist(),
            "beta_eur_mwh_per_unit_anomaly": model.beta,
            "beta_se": model.beta_se,
            "beta_t": model.beta / model.beta_se,
            "r2": model.r2,
            "residual_sd_eur_mwh": float(np.nanstd(model.resid.to_numpy(), ddof=1)),
        },
    }
    (RESULTS_DIR / "revenue.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("overall_capture_ratio", "capture_model")}, indent=1))
    print(json.dumps(out["correlation_volume_anomaly_vs"], indent=1))


if __name__ == "__main__":
    main()
