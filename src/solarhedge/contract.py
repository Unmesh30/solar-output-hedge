"""Monthly put on the regional PV index (M2) and its pricing (M3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def strikes(hist_index: pd.DataFrame, quantile: float) -> np.ndarray:
    """Strike per calendar month: the given percentile of historical monthly index totals.

    Uses numpy's default linear interpolation between order statistics.
    """
    return np.array([np.quantile(hist_index[m].dropna(), quantile) for m in range(1, 13)])


def put_payoff(
    index: np.ndarray, strike: np.ndarray, tick: np.ndarray, size_kwp: float
) -> np.ndarray:
    """Payoff in EUR: ``size x tick x max(K - I, 0)``, months on the last axis.

    ``index`` and ``strike`` are kWh/kWp, ``tick`` is EUR/kWh, so the payoff is
    roughly the revenue lost on the energy shortfall below the strike.
    """
    return size_kwp * tick * np.maximum(strike - np.asarray(index, dtype=float), 0.0)


def payoff_stats(payoff: np.ndarray) -> dict[str, np.ndarray]:
    """Mean, standard deviation, standard error and share of positive payoffs by column."""
    n = payoff.shape[0]
    sd = payoff.std(axis=0, ddof=1)
    return {
        "mean": payoff.mean(axis=0),
        "sd": sd,
        "se": sd / np.sqrt(n),
        "share_positive": (payoff > 0).mean(axis=0),
        "n": n,
    }


def premiums(
    mean: float, sd: float, loadings: list[float], lambdas: list[float]
) -> dict[str, float]:
    """Premiums under the expected-value and standard-deviation principles.

    Expected value: ``E[X] (1 + loading)``. Standard deviation: ``E[X] + lambda SD[X]``.
    """
    out = {f"ev_loading_{loading:g}": mean * (1.0 + loading) for loading in loadings}
    out.update({f"sd_lambda_{lam:g}": mean + lam * sd for lam in lambdas})
    return out


def price_table(
    burn: np.ndarray,
    mc: np.ndarray,
    mc_ar: np.ndarray | None,
    strip_months: list[int],
    loadings: list[float],
    lambdas: list[float],
) -> dict[str, Any]:
    """Burn-analysis and Monte Carlo prices per month and for the strip.

    ``burn`` is the historical payoff table (years x 12), ``mc`` and ``mc_ar``
    simulated payoffs (paths x 12). The strip pays the sum of its months' payoffs;
    its SD comes from that sum, so it reflects diversification across months.
    """
    cols = [m - 1 for m in strip_months]
    sources = {"burn": burn, "mc": mc}
    if mc_ar is not None:
        sources["mc_ar"] = mc_ar
    out: dict[str, Any] = {"monthly": [], "strip": {}}
    stats = {k: payoff_stats(v) for k, v in sources.items()}
    strip_stats = {
        k: payoff_stats(v[:, cols].sum(axis=1, keepdims=True)) for k, v in sources.items()
    }
    for m in range(12):
        row: dict[str, Any] = {"month": m + 1}
        for k, st in stats.items():
            row[k] = {
                "expected_payoff": float(st["mean"][m]),
                "sd": float(st["sd"][m]),
                "se": float(st["se"][m]),
                "share_positive": float(st["share_positive"][m]),
                "premiums": premiums(float(st["mean"][m]), float(st["sd"][m]), loadings, lambdas),
            }
        out["monthly"].append(row)
    for k, st in strip_stats.items():
        out["strip"][k] = {
            "expected_payoff": float(st["mean"][0]),
            "sd": float(st["sd"][0]),
            "se": float(st["se"][0]),
            "share_positive": float(st["share_positive"][0]),
            "premiums": premiums(float(st["mean"][0]), float(st["sd"][0]), loadings, lambdas),
        }
    return out
