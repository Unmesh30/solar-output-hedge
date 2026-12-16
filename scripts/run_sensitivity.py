"""M7: sensitivity of premiums and hedge effectiveness to strike, loading and index sites.

All effectiveness numbers are net of premium and come from the simulation (50,000
paths) unless marked as history. Writes ``results/sensitivity.json``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from solarhedge import contract, hedge, revenue, sites
from solarhedge.config import PROCESSED_DIR, RESULTS_DIR, load_config
from solarhedge.data import load_daily
from solarhedge.pipeline import fit_joint, with_window


def season_summary(e: dict) -> dict:
    """The April-September and pooled-monthly numbers reported for each case."""
    s = e["apr_sep"]
    return {
        "apr_sep_unhedged_sd": s["unhedged"]["sd"],
        "apr_sep_hedged_sd": s["ratio_1"]["sd"],
        "apr_sep_variance_reduction_ratio_1": s["ratio_1"]["variance_reduction"],
        "apr_sep_variance_reduction_opt": s["ratio_opt"]["variance_reduction"],
        "apr_sep_opt_ratio": s["opt_ratio"],
        "apr_sep_mean_change": s["ratio_1"]["mean"] - s["unhedged"]["mean"],
        "apr_sep_var_level_change": s["ratio_1"]["var_level"] - s["unhedged"]["var_level"],
        "apr_sep_cvar_level_change": s["ratio_1"]["cvar_level"] - s["unhedged"]["cvar_level"],
        "monthly_pooled_variance_reduction_ratio_1": e["monthly_pooled"][
            "variance_reduction_ratio_1"
        ],
        "monthly_pooled_variance_reduction_opt": e["monthly_pooled"][
            "variance_reduction_ratio_opt"
        ],
    }


def lenses(
    sim_plant: np.ndarray,
    payoff: np.ndarray,
    premium: np.ndarray,
    tick: np.ndarray,
    size: float,
    cp_sim: np.ndarray,
    alpha: float,
    strip: list[int],
) -> dict:
    """Volume-only and actual-price effectiveness summaries for one case."""
    u_vol = size * tick * sim_plant
    u_act = size * sim_plant * cp_sim / 1000.0
    return {
        "volume_only": season_summary(hedge.effectiveness(u_vol, payoff, premium, alpha, strip)),
        "actual_prices": season_summary(hedge.effectiveness(u_act, payoff, premium, alpha, strip)),
    }


def capture_prices(sim_plant: np.ndarray, hist_plant: pd.DataFrame, seed: int) -> np.ndarray:
    """Simulated capture prices for a set of plant paths (as in M5)."""
    rev = pd.read_csv(RESULTS_DIR / "revenue_monthly.csv", index_col=0, parse_dates=True)
    model = revenue.CaptureModel.fit(rev["capture_eur_mwh"], rev["volume_anomaly"])
    anom = revenue.relative_anomaly(sim_plant, hist_plant.mean().to_numpy())
    cp, _ = model.simulate(anom, np.random.default_rng(seed))
    return cp


def main() -> None:
    data_cfg, cfg = load_config("data.yaml"), load_config("model.yaml")
    selection = json.loads((RESULTS_DIR / "window_selection.json").read_text())
    chosen = selection["windows"][selection["selected"]]
    cfg = with_window(cfg, chosen["half_window_days"], chosen["season_bounded"])
    con, prem_cfg = cfg["contract"], cfg["premium"]
    size, strip, alpha = con["size_kwp"], con["strip_months"], cfg["hedge"]["tail_alpha"]
    loading_main = cfg["hedge"]["premium_loading"]
    seed = cfg["simulation"]["seed"] + 1
    prem = json.loads((RESULTS_DIR / "premiums.json").read_text())
    tick = np.array(prem["tick_eur_per_kwh"])
    sim = np.load(PROCESSED_DIR / "sim_main.npz")
    years = sim["years"]
    hist_plant = pd.DataFrame(sim["hist_plant"], index=years, columns=range(1, 13))
    cp_main = capture_prices(sim["plant"], hist_plant, seed)
    cols = [m - 1 for m in strip]
    out: dict = {"premium_basis_for_effectiveness": f"MC x (1 + {loading_main})"}

    # Strike level.
    out["strike"] = {}
    for q in con["strike_quantiles"]:
        b = prem["by_strike"][str(q)]
        k = np.array(b["strike_kwh_per_kwp"])
        x = contract.put_payoff(sim["index"], k, tick, size)
        p = x.mean(axis=0) * (1.0 + loading_main)
        out["strike"][str(q)] = {
            "strip_burn_expected": b["strip"]["burn"]["expected_payoff"],
            "strip_mc_expected": b["strip"]["mc"]["expected_payoff"],
            "strip_mc_ar_expected": b["strip"]["mc_ar"]["expected_payoff"],
            "strip_premium_mc": float(p[cols].sum()),
            **lenses(sim["plant"], x, p, tick, size, cp_main, alpha, strip),
        }

    # Premium principle and loading (main strike).
    q = str(con["strike_quantile"])
    k = np.array(prem["by_strike"][q]["strike_kwh_per_kwp"])
    x = contract.put_payoff(sim["index"], k, tick, size)
    out["premium_principle"] = {}
    keys = [f"ev_loading_{v:g}" for v in prem_cfg["loadings"]]
    keys += [f"sd_lambda_{v:g}" for v in prem_cfg["sd_lambdas"]]
    for key in keys:
        for source in ("mc", "burn"):
            p = np.array([r[source]["premiums"][key] for r in prem["by_strike"][q]["monthly"]])
            out["premium_principle"][f"{source}_{key}"] = {
                "strip_premium": float(p[cols].sum()),
                **lenses(sim["plant"], x, p, tick, size, cp_main, alpha, strip),
            }

    # Number of index sites.
    daily = load_daily()
    plant = data_cfg["plant"]["name"]
    variants = sites.index_variants(data_cfg, cfg["sensitivity"]["nearest_k"])
    dist = sites.distances_to_plant(data_cfg)
    out["index_sites"] = {"distance_to_plant_km": dist, "variants": {}}
    for name, members in variants.items():
        jv = fit_joint(daily, plant, members, cfg)
        k_v = contract.strikes(jv.hist_index, con["strike_quantile"])
        x_sim = contract.put_payoff(jv.sim_index, k_v, tick, size)
        x_hist = contract.put_payoff(jv.hist_index.to_numpy(), k_v, tick, size)
        p = x_sim.mean(axis=0) * (1.0 + loading_main)
        dev_p = (jv.hist_plant - jv.hist_plant.mean()).to_numpy().ravel()
        dev_i = (jv.hist_index - jv.hist_index.mean()).to_numpy().ravel()
        ratio = [r["sim_sd"] / r["hist_sd"] for r in jv.fit_index]
        cp = capture_prices(jv.sim_plant, jv.hist_plant, seed)
        hist_e = hedge.effectiveness(
            size * tick * jv.hist_plant.to_numpy(), x_hist, p, alpha, strip
        )
        out["index_sites"]["variants"][name] = {
            "sites": members,
            "monthly_anomaly_correlation_with_plant": float(np.corrcoef(dev_p, dev_i)[0, 1]),
            "index_failed_months": jv.failed_months["index"],
            "plant_failed_months": jv.failed_months["plant"],
            "index_median_sd_ratio": float(np.median(ratio)),
            "strip_burn_expected": float(x_hist[:, cols].sum(axis=1).mean()),
            "strip_mc_expected": float(x_sim[:, cols].sum(axis=1).mean()),
            **lenses(jv.sim_plant, x_sim, p, tick, size, cp, alpha, strip),
            "volume_only_history": season_summary(hist_e),
        }
    # Block window: every candidate window, main index, main strike.
    index_sites = variants[sites.MAIN_INDEX]
    out["block_window"] = {"selected": selection["selected"], "windows": {}}
    for label, w in selection["windows"].items():
        if not w["candidate"]:
            continue
        jv = fit_joint(
            daily, plant, index_sites, with_window(cfg, w["half_window_days"], w["season_bounded"])
        )
        x_sim = contract.put_payoff(jv.sim_index, k, tick, size)
        x_hist = contract.put_payoff(jv.hist_index.to_numpy(), k, tick, size)
        p = x_sim.mean(axis=0) * (1.0 + loading_main)
        cp = capture_prices(jv.sim_plant, jv.hist_plant, seed)
        out["block_window"]["windows"][label] = {
            "september_sd_ratio_index": w["september_sd_ratio_index"],
            "strip_burn_expected": float(x_hist[:, cols].sum(axis=1).mean()),
            "strip_mc_expected": float(x_sim[:, cols].sum(axis=1).mean()),
            "september_burn_expected": float(x_hist[:, 8].mean()),
            "september_mc_expected": float(x_sim[:, 8].mean()),
            **lenses(jv.sim_plant, x_sim, p, tick, size, cp, alpha, strip),
        }

    # Tick: main (output-weighted mean capture price) vs median monthly capture price.
    rev_json = json.loads((RESULTS_DIR / "revenue.json").read_text())
    out["tick"] = {}
    hist_index = sim["hist_index"]
    for label, t in (
        ("mean_capture_main", tick),
        ("median_capture", np.array(rev_json["tick_median_eur_per_kwh_by_month"])),
    ):
        x_sim = contract.put_payoff(sim["index"], k, t, size)
        x_hist = contract.put_payoff(hist_index, k, t, size)
        p = x_sim.mean(axis=0) * (1.0 + loading_main)
        u_vol = size * t * sim["plant"]
        e_vol = hedge.effectiveness(u_vol, x_sim, p, alpha, strip)
        out["tick"][label] = {
            "tick_eur_per_mwh": (t * 1000.0).round(2).tolist(),
            "strip_burn_expected": float(x_hist[:, cols].sum(axis=1).mean()),
            "strip_mc_expected": float(x_sim[:, cols].sum(axis=1).mean()),
            "strip_premium_mc": float(p[cols].sum()),
            # Per calendar month, revenue and payoff both scale with that month's
            # tick, so these variance reductions cannot depend on it.
            "volume_only_monthly_variance_reduction_ratio_1": [
                1.0 - (r["ratio_1"]["sd"] / r["unhedged"]["sd"]) ** 2 for r in e_vol["monthly"]
            ],
            **lenses(sim["plant"], x_sim, p, t, size, cp_main, alpha, strip),
        }

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "sensitivity.json").write_text(json.dumps(out, indent=2) + "\n")

    print("wrote results/sensitivity.json")


if __name__ == "__main__":
    main()
