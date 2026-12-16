"""Validation of the volume model: residual autocorrelation and monthly-total fit."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf


def residual_acf(resid: pd.Series, nlags: int) -> np.ndarray:
    """Autocorrelation of a series with gaps; pairs involving a NaN are skipped."""
    return acf(resid.to_numpy(), nlags=nlags, missing="conservative", fft=False)


def ljung_box(resid: pd.Series, lags: int, n_params: int) -> dict[str, float]:
    """Ljung-Box test of no autocorrelation up to ``lags``.

    ``Q = n (n + 2) sum_k r_k^2 / (n - k)``, compared with a chi-squared distribution
    with ``lags - n_params`` degrees of freedom (``n_params`` = AR order).
    """
    r = residual_acf(resid, lags)[1:]
    n = int(resid.notna().sum())
    k = np.arange(1, lags + 1)
    q = float(n * (n + 2) * np.sum(r**2 / (n - k)))
    df = lags - n_params
    return {"lags": lags, "q": q, "df": df, "p_value": float(stats.chi2.sf(q, df))}


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj.tolist()


def monthly_fit(
    hist: pd.DataFrame, sim: np.ndarray, quantiles: list[float], alpha: float
) -> list[dict[str, Any]]:
    """Compare historical and simulated monthly totals for each calendar month.

    ``hist`` is years x months 1..12, ``sim`` is paths x 12. For each month: a
    two-sample Kolmogorov-Smirnov test, historical and simulated quantiles, means and
    standard deviations, and the share of historical years inside the simulated
    5-95 % range (about 90 % if the model fits). A month passes if the KS p-value is
    at least ``alpha``.
    """
    rows = []
    for m in range(1, 13):
        h = hist[m].dropna().to_numpy()
        s = sim[:, m - 1]
        ks = stats.ks_2samp(h, s)
        lo, hi = np.quantile(s, [0.05, 0.95])
        rows.append(
            {
                "month": m,
                "n_hist": len(h),
                "ks_stat": float(ks.statistic),
                "ks_p": float(ks.pvalue),
                "pass": bool(ks.pvalue >= alpha),
                "hist_mean": float(h.mean()),
                "sim_mean": float(s.mean()),
                "hist_sd": float(h.std(ddof=1)),
                "sim_sd": float(s.std(ddof=1)),
                "hist_quantiles": dict(
                    zip(map(str, quantiles), np.quantile(h, quantiles).tolist(), strict=True)
                ),
                "sim_quantiles": dict(
                    zip(map(str, quantiles), np.quantile(s, quantiles).tolist(), strict=True)
                ),
                "share_hist_in_sim_5_95": float(np.mean((h >= lo) & (h <= hi))),
            }
        )
    for row, p_adj in zip(rows, holm([r["ks_p"] for r in rows]), strict=True):
        row["ks_p_holm"] = p_adj
    return rows
