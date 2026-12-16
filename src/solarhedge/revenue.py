"""Plant revenue, capture prices (M4) and the capture-price model used in M5."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LOCAL_TZ = "Europe/Rome"


def monthly_capture(joint: pd.DataFrame, tz: str = LOCAL_TZ) -> pd.DataFrame:
    """Output-weighted (capture) price per local calendar month, EUR/MWh.

    ``capture = sum_h(E_h * P_h) / sum_h(E_h)`` over hours with a price and outside
    plant satellite-gap days (their output is zero-filled, not measured).
    """
    ok = joint[~joint["plant_gap_day"].astype(bool)]
    local = ok.index.tz_convert(tz)
    key = local.tz_localize(None).to_period("M")
    e, p = ok["plant_kwh_per_kwp"], ok["price_eur_mwh"]
    grouped = pd.DataFrame({"ep": (e * p).to_numpy(), "e": e.to_numpy()}, index=key)
    sums = grouped.groupby(level=0).sum()
    out = pd.DataFrame({"capture_eur_mwh": sums["ep"] / sums["e"]})
    out.index = out.index.to_timestamp()
    out.index.name = "month"
    return out


def monthly_revenue(
    capture: pd.Series, energy_kwh_per_kwp: pd.Series, baseload: pd.Series, size_kwp: float
) -> pd.DataFrame:
    """Monthly revenue table on the months where a capture price exists.

    Revenue (EUR) = size (kWp) x monthly energy (kWh/kWp) x capture price (EUR/MWh)
    / 1000. Using the gap-filled monthly energy with the capture price of the valid
    hours keeps satellite gaps from lowering revenue.
    """
    df = pd.DataFrame(
        {
            "energy_kwh": energy_kwh_per_kwp.reindex(capture.index) * size_kwp,
            "capture_eur_mwh": capture,
            "baseload_eur_mwh": baseload.reindex(capture.index),
        }
    )
    df["revenue_eur"] = df["energy_kwh"] * df["capture_eur_mwh"] / 1000.0
    df["capture_ratio"] = df["capture_eur_mwh"] / df["baseload_eur_mwh"]
    return df


def tick_by_month(rev: pd.DataFrame) -> pd.Series:
    """Average historical capture price per calendar month, EUR/kWh.

    Pooled over years as total revenue / total energy, i.e. weighted by output.
    """
    g = rev.groupby(rev.index.month)
    tick = g["revenue_eur"].sum() / g["energy_kwh"].sum()
    tick.index.name = "month"
    return tick.rename("tick_eur_per_kwh")


@dataclass
class CaptureModel:
    """Monthly capture price = calendar-month mean + beta x volume anomaly + residual.

    Residuals are kept as a years x months table and resampled by whole years, so
    a simulated year carries one historical year's price shocks (for example all of
    2022), keeping their persistence across months.
    """

    alpha: np.ndarray  # 12 calendar-month means, EUR/MWh
    beta: float  # EUR/MWh per unit of relative volume anomaly
    beta_se: float
    r2: float
    resid: pd.DataFrame  # years x months, EUR/MWh

    @classmethod
    def fit(cls, capture: pd.Series, anomaly: pd.Series) -> CaptureModel:
        """OLS of capture price on 12 month dummies and the relative volume anomaly."""
        months = capture.index.month.to_numpy()
        x = np.column_stack(
            [(months == m).astype(float) for m in range(1, 13)]
            + [anomaly.reindex(capture.index).to_numpy()]
        )
        y = capture.to_numpy()
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        fitted = x @ coef
        e = y - fitted
        n, k = x.shape
        s2 = float(e @ e) / (n - k)
        cov = s2 * np.linalg.inv(x.T @ x)
        r2 = 1.0 - float(e @ e) / float(np.sum((y - y.mean()) ** 2))
        resid = pd.DataFrame({"year": capture.index.year, "month": months, "e": e}).pivot(
            index="year", columns="month", values="e"
        )
        return cls(coef[:12], float(coef[12]), float(np.sqrt(cov[12, 12])), r2, resid)

    def simulate(
        self, anomaly: np.ndarray, rng: np.random.Generator, floor: float = 0.0
    ) -> tuple[np.ndarray, float]:
        """Simulated capture prices (paths x 12) and the share floored at ``floor``.

        The floor stops a large negative residual from producing a negative monthly
        capture price, which the 2015-2023 sample never shows.
        """
        years = rng.integers(0, len(self.resid), size=anomaly.shape[0])
        cp = self.alpha + self.beta * anomaly + self.resid.to_numpy()[years]
        floored = float(np.mean(cp < floor))
        return np.maximum(cp, floor), floored


def relative_anomaly(values: pd.DataFrame | np.ndarray, means: np.ndarray) -> np.ndarray:
    """Relative anomaly ``x / mean - 1`` per calendar month (last axis = months)."""
    return np.asarray(values, dtype=float) / means - 1.0
