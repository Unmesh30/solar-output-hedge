"""M5-M6: hedge effectiveness of the index puts (net of premium) and basis risk.

Lens (i), volume only: revenue = size x tick_m x plant energy (fixed expected
price), history 2005-2023 and simulation. Lens (ii), actual prices: historical
revenue 2015-2023, and simulated revenue with a capture-price model (calendar-month
mean + slope on the volume anomaly + whole-year residual bootstrap).

Writes ``results/hedge_effectiveness.json``, ``results/basis_risk.json`` and
``data/processed/hedge_sim.npz`` (season totals for the figures).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from solarhedge import contract, hedge, revenue
from solarhedge.config import PROCESSED_DIR, RESULTS_DIR, load_config


def load_main() -> dict:
    """Simulated and historical monthly totals, ticks, strikes and premiums."""
    cfg = load_config("model.yaml")
    sim = np.load(PROCESSED_DIR / "sim_main.npz")
    years = sim["years"]
    prem = json.loads((RESULTS_DIR / "premiums.json").read_text())
    q = str(cfg["contract"]["strike_quantile"])
    loading = cfg["hedge"]["premium_loading"]
    expected = np.array([r["mc"]["expected_payoff"] for r in prem["by_strike"][q]["monthly"]])
    return {
        "cfg": cfg,
        "years": years,
        "sim_plant": sim["plant"],
        "sim_index": sim["index"],
        "hist_plant": pd.DataFrame(sim["hist_plant"], index=years, columns=range(1, 13)),
        "hist_index": pd.DataFrame(sim["hist_index"], index=years, columns=range(1, 13)),
        "tick": np.array(prem["tick_eur_per_kwh"]),
        "strike": np.array(prem["by_strike"][q]["strike_kwh_per_kwp"]),
        "premium": expected * (1.0 + loading),
    }


def capture_simulation(d: dict, rev: pd.DataFrame) -> tuple[np.ndarray, float, dict]:
    """Simulated monthly capture prices (paths x 12) for lens (ii)."""
    model = revenue.CaptureModel.fit(rev["capture_eur_mwh"], rev["volume_anomaly"])
    means = d["hist_plant"].mean().to_numpy()
    anom = revenue.relative_anomaly(d["sim_plant"], means)
    rng = np.random.default_rng(d["cfg"]["simulation"]["seed"] + 1)
    cp, floored = model.simulate(anom, rng)
    return cp, floored, {"beta": model.beta, "r2": model.r2}


def basis_risk(d: dict, size: float, alpha: float, strip: list[int]) -> dict:
    """Plant vs index: correlations, regression and the own-output-put benchmark."""
    hp, hi = d["hist_plant"], d["hist_index"]
    dev_p = (hp - hp.mean()).to_numpy()
    dev_i = (hi - hi.mean()).to_numpy()
    reg = stats.linregress(dev_i.ravel(), dev_p.ravel())
    resid = dev_p.ravel() - (reg.intercept + reg.slope * dev_i.ravel())
    by_month = [float(np.corrcoef(dev_p[:, m], dev_i[:, m])[0, 1]) for m in range(12)]
    sp, si = d["sim_plant"], d["sim_index"]
    sim_corr = [float(np.corrcoef(sp[:, m], si[:, m])[0, 1]) for m in range(12)]
    vol_model = json.loads((RESULTS_DIR / "volume_model.json").read_text())

    # Benchmark: the same put written on the plant's own output (strike = its own
    # 20th percentile). The gap between its effect and the index put's is basis risk.
    q = d["cfg"]["contract"]["strike_quantile"]
    loading = d["cfg"]["hedge"]["premium_loading"]
    k_own = contract.strikes(hp, q)
    tick = d["tick"]
    lens = {}
    for source, plant, index in (("simulation", sp, si), ("history", hp.to_numpy(), hi.to_numpy())):
        u = size * tick * plant
        x_idx = contract.put_payoff(index, d["strike"], tick, size)
        x_own = contract.put_payoff(plant, k_own, tick, size)
        p_own = contract.put_payoff(sp, k_own, tick, size).mean(axis=0) * (1.0 + loading)
        e_idx = hedge.effectiveness(u, x_idx, d["premium"], alpha, strip)
        e_own = hedge.effectiveness(u, x_own, p_own, alpha, strip)
        summary = {}
        for name, e in (("index_put", e_idx), ("own_output_put", e_own)):
            summary[name] = {
                "monthly_pooled_variance_reduction_ratio_1": e["monthly_pooled"][
                    "variance_reduction_ratio_1"
                ],
                "monthly_pooled_variance_reduction_opt": e["monthly_pooled"][
                    "variance_reduction_ratio_opt"
                ],
                "apr_sep_variance_reduction_ratio_1": e["apr_sep"]["ratio_1"]["variance_reduction"],
                "apr_sep_variance_reduction_opt": e["apr_sep"]["ratio_opt"]["variance_reduction"],
            }
        own = summary["own_output_put"]["monthly_pooled_variance_reduction_opt"]
        idx = summary["index_put"]["monthly_pooled_variance_reduction_opt"]
        summary["share_of_own_put_effect_lost_to_basis_monthly_opt"] = 1.0 - idx / own
        own_s = summary["own_output_put"]["apr_sep_variance_reduction_opt"]
        idx_s = summary["index_put"]["apr_sep_variance_reduction_opt"]
        summary["share_of_own_put_effect_lost_to_basis_apr_sep_opt"] = 1.0 - idx_s / own_s
        lens[source] = summary
    return {
        "daily_z_correlation": vol_model["z_correlation_plant_index"],
        "monthly_anomaly_correlation_hist_pooled": float(
            np.corrcoef(dev_p.ravel(), dev_i.ravel())[0, 1]
        ),
        "monthly_anomaly_correlation_hist_by_month": by_month,
        "monthly_correlation_sim_by_month": sim_corr,
        "regression_plant_on_index_monthly_anomaly": {
            "slope": float(reg.slope),
            "r2": float(reg.rvalue**2),
            "residual_sd_kwh_per_kwp": float(resid.std(ddof=2)),
            "residual_sd_eur_at_mean_tick": float(resid.std(ddof=2) * size * tick.mean()),
            "unexplained_variance_share": float(1.0 - reg.rvalue**2),
        },
        "own_output_strike_kwh_per_kwp": k_own.tolist(),
        "volume_lens_effect": lens,
    }


def main() -> None:
    d = load_main()
    cfg = d["cfg"]
    size, alpha = cfg["contract"]["size_kwp"], cfg["hedge"]["tail_alpha"]
    strip = cfg["contract"]["strip_months"]
    tick, k, premium = d["tick"], d["strike"], d["premium"]

    rev = pd.read_csv(RESULTS_DIR / "revenue_monthly.csv", index_col=0, parse_dates=True)
    rev_years = sorted(set(rev.index.year))
    hist_rev = (
        pd.DataFrame({"y": rev.index.year, "m": rev.index.month, "r": rev["revenue_eur"]})
        .pivot(index="y", columns="m", values="r")
        .to_numpy()
    )
    cp_sim, floored, cap = capture_simulation(d, rev)

    hp, hi = d["hist_plant"].to_numpy(), d["hist_index"].to_numpy()
    x_hist = contract.put_payoff(hi, k, tick, size)
    x_sim = contract.put_payoff(d["sim_index"], k, tick, size)
    overlap = np.isin(d["years"], rev_years)
    cases = {
        "volume_only": {
            "simulation": (size * tick * d["sim_plant"], x_sim),
            "history": (size * tick * hp, x_hist),
        },
        "actual_prices": {
            "simulation": (size * d["sim_plant"] * cp_sim / 1000.0, x_sim),
            "history": (hist_rev, x_hist[overlap]),
        },
    }
    out = {
        "premium_basis": "Monte Carlo expected payoff x (1 + {})".format(
            cfg["hedge"]["premium_loading"]
        ),
        "premium_eur_by_month": premium.tolist(),
        "strike_quantile": cfg["contract"]["strike_quantile"],
        "tail_alpha": alpha,
        "capture_price_simulation": {"share_floored_at_zero": floored, **cap},
        "lenses": {},
    }
    seasons = {}
    cols = [m - 1 for m in strip]
    for lens, sources in cases.items():
        out["lenses"][lens] = {}
        for source, (u, x) in sources.items():
            e = hedge.effectiveness(u, x, premium, alpha, strip)
            e["n_rows"] = int(u.shape[0])
            out["lenses"][lens][source] = e
            if source == "simulation":
                r = u[:, cols].sum(axis=1)
                xs = x[:, cols].sum(axis=1)
                ps = float(premium[cols].sum())
                seasons[f"{lens}_unhedged"] = r
                seasons[f"{lens}_ratio_1"] = r + xs - ps
                seasons[f"{lens}_ratio_opt"] = r + e["apr_sep"]["opt_ratio"] * (xs - ps)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "hedge_effectiveness.json").write_text(json.dumps(out, indent=2) + "\n")
    basis = basis_risk(d, size, alpha, strip)
    (RESULTS_DIR / "basis_risk.json").write_text(json.dumps(basis, indent=2) + "\n")
    np.savez_compressed(PROCESSED_DIR / "hedge_sim.npz", **seasons)

    print("wrote results/hedge_effectiveness.json and results/basis_risk.json")


if __name__ == "__main__":
    main()
