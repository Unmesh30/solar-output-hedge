"""Hedge effectiveness (M5): risk measures, hedged revenue and hedge ratios."""

from __future__ import annotations

from typing import Any

import numpy as np


def risk_metrics(x: np.ndarray, alpha: float) -> dict[str, float]:
    """Mean, SD, and the lower tail of a revenue sample (higher is better).

    ``var_level`` is the ``alpha`` quantile of revenue (5 % VaR expressed as a
    revenue level); ``cvar_level`` is the mean revenue at or below it (CVaR). With
    few observations both sit near the minimum.
    """
    x = np.asarray(x, dtype=float)
    q = float(np.quantile(x, alpha))
    return {
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)),
        "var_level": q,
        "cvar_level": float(x[x <= q].mean()),
        "n": int(x.size),
    }


def hedged_revenue(
    revenue: np.ndarray, payoff: np.ndarray, premium: np.ndarray, ratio: float
) -> np.ndarray:
    """Revenue net of the hedge: ``R + h (payoff - premium)``."""
    return revenue + ratio * (payoff - premium)


def min_variance_ratio(revenue: np.ndarray, payoff: np.ndarray) -> float:
    """Hedge ratio minimising Var(R + h X): slope of the revenue shortfall on the payoff.

    ``h* = Cov(-R, X) / Var(X)``. For 2-D inputs (rows x calendar months) both are
    demeaned per month first, so the ratio reflects risk within each month and not
    the seasonal pattern; the premium is constant and does not affect it.
    """
    r = np.asarray(revenue, dtype=float)
    x = np.asarray(payoff, dtype=float)
    r = r - r.mean(axis=0)
    x = x - x.mean(axis=0)
    return float(-np.sum(r * x) / np.sum(x * x))


def effectiveness(
    revenue: np.ndarray,
    payoff: np.ndarray,
    premium: np.ndarray,
    alpha: float,
    season_months: list[int],
) -> dict[str, Any]:
    """Unhedged vs hedged revenue risk, monthly and over the season and the year.

    ``revenue`` and ``payoff`` are rows x 12 (EUR), ``premium`` has 12 entries. For
    each horizon the hedge is shown at ratio 1 and at that horizon's minimum-variance
    ratio. The season uses only its months' puts (the strip). "monthly_pooled"
    variance reduction is ``1 - sum_m Var(H_m) / sum_m Var(R_m)``.
    """
    out: dict[str, Any] = {}
    h_month = min_variance_ratio(revenue, payoff)
    monthly = []
    for m in range(12):
        row = {"month": m + 1, "unhedged": risk_metrics(revenue[:, m], alpha)}
        for label, h in (("ratio_1", 1.0), ("ratio_opt", h_month)):
            row[label] = risk_metrics(
                hedged_revenue(revenue[:, m], payoff[:, m], premium[m], h), alpha
            )
        monthly.append(row)
    out["monthly"] = monthly
    pooled = {"opt_ratio": h_month}
    unhedged_var = np.sum(revenue.var(axis=0, ddof=1))
    for label, h in (("ratio_1", 1.0), ("ratio_opt", h_month)):
        hedged = hedged_revenue(revenue, payoff, premium, h)
        pooled[f"variance_reduction_{label}"] = float(
            1.0 - np.sum(hedged.var(axis=0, ddof=1)) / unhedged_var
        )
    out["monthly_pooled"] = pooled
    for name, months in (("apr_sep", season_months), ("annual", list(range(1, 13)))):
        cols = [m - 1 for m in months]
        r = revenue[:, cols].sum(axis=1)
        x = payoff[:, cols].sum(axis=1)
        p = float(np.sum(premium[cols]))
        h = min_variance_ratio(r, x)
        block = {"opt_ratio": h, "premium": p, "unhedged": risk_metrics(r, alpha)}
        for label, ratio in (("ratio_1", 1.0), ("ratio_opt", h)):
            hedged = hedged_revenue(r, x, p, ratio)
            block[label] = risk_metrics(hedged, alpha)
            block[label]["variance_reduction"] = float(1.0 - hedged.var(ddof=1) / r.var(ddof=1))
        out[name] = block
    return out
