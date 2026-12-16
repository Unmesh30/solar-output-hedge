"""M1: fit the daily volume model to the plant and the main index, simulate, validate.

Writes ``results/volume_model.json`` (parameters and diagnostics) and
``results/volume_validation.json`` (simulated vs historical monthly totals per
calendar month, spread ratios, April-September and annual totals) for the main
model (monthly block bootstrap) and the AR comparison model. Simulated monthly
totals go to ``data/processed/sim_main.npz`` for the pricing and hedging steps.
"""

from __future__ import annotations

import copy
import json

import numpy as np
from scipy import stats

from solarhedge import sites, volume
from solarhedge.config import PROCESSED_DIR, RESULTS_DIR, load_config
from solarhedge.data import load_daily
from solarhedge.pipeline import fit_joint, model_summary, window_summary, with_window


def total_check(hist, sim, months: list[int]) -> dict[str, float]:
    """KS comparison and spread ratio of historical vs simulated totals over months."""
    h = hist[months].sum(axis=1, skipna=False).dropna().to_numpy()
    s = sim[:, [m - 1 for m in months]].sum(axis=1)
    ks = stats.ks_2samp(h, s)
    return {
        "months": months,
        "ks_stat": float(ks.statistic),
        "ks_p": float(ks.pvalue),
        "hist_mean": float(h.mean()),
        "sim_mean": float(s.mean()),
        "hist_sd": float(h.std(ddof=1)),
        "sim_sd": float(s.std(ddof=1)),
        "sd_ratio_sim_to_hist": float(s.std(ddof=1) / h.std(ddof=1)),
    }


def model_validation(fit_plant, fit_index, sims, hists, strip) -> dict:
    """Monthly checks plus spread ratios and multi-month totals for one simulation."""
    out = {}
    for name, rows in (("plant", fit_plant), ("index", fit_index)):
        ratio = [r["sim_sd"] / r["hist_sd"] for r in rows]
        out[name] = {
            "failed_months": [r["month"] for r in rows if not r["pass"]],
            "sd_ratio_sim_to_hist": ratio,
            "median_sd_ratio": float(np.median(ratio)),
            "months_with_sd_ratio_below_1": int(np.sum(np.array(ratio) < 1)),
            "months": rows,
            "apr_sep": total_check(hists[name], sims[name], strip),
            "annual": total_check(hists[name], sims[name], list(range(1, 13))),
        }
    return out


def window_label(half_window: int, season_bounded: bool) -> str:
    """Short name of a block window, e.g. ``pm15`` or ``pm30_season``."""
    return f"pm{half_window}" + ("_season" if season_bounded else "")


def select_window(daily, plant: str, index_sites: list[str], cfg: dict) -> dict:
    """Choose the block window and write ``results/window_selection.json``.

    Rule: among the configured candidates whose months all pass the KS check (plant
    and index), take the one whose September index spread ratio is closest to 1.
    Narrower windows are evaluated for information only.
    """
    sim = cfg["simulation"]
    evaluated = {}
    for cand in sim["block_window_candidates"]:
        h, sb = cand["half_window_days"], cand["season_bounded"]
        jv = fit_joint(daily, plant, index_sites, with_window(cfg, h, sb))
        evaluated[window_label(h, sb)] = {**cand, "candidate": True, **window_summary(jv)}
    for h in sim["block_window_information"]:
        jv = fit_joint(daily, plant, index_sites, with_window(cfg, h, False))
        evaluated[window_label(h, False)] = {
            "half_window_days": h,
            "season_bounded": False,
            "candidate": False,
            **window_summary(jv),
        }
    passing = {k: v for k, v in evaluated.items() if v["candidate"] and v["all_months_pass"]}
    if not passing:
        raise RuntimeError("No block window passes the monthly checks")
    chosen = min(passing, key=lambda k: abs(passing[k]["september_sd_ratio_index"] - 1.0))
    out = {
        "rule": (
            "all months pass KS (plant and index); then September index SD ratio closest to 1"
        ),
        "selected": chosen,
        "windows": evaluated,
    }
    (RESULTS_DIR / "window_selection.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"selected block window: {chosen}")
    return evaluated[chosen]


def main() -> None:
    data_cfg, cfg = load_config("data.yaml"), load_config("model.yaml")
    daily = load_daily()
    plant = data_cfg["plant"]["name"]
    index_sites = sites.index_variants(data_cfg, cfg["sensitivity"]["nearest_k"])[sites.MAIN_INDEX]
    window = select_window(daily, plant, index_sites, cfg)
    cfg = with_window(cfg, window["half_window_days"], window["season_bounded"])
    jv = fit_joint(daily, plant, index_sites, cfg, with_ar=True)

    # Level check of the standardised residuals with 3 harmonics only, the setting of
    # the first fit, for comparison with the BIC choice.
    vm3 = copy.deepcopy(cfg["volume_model"])
    vm3["harmonic_candidates"] = [3]
    z3 = {
        "plant": volume.z_level_by_month(volume.fit_volume_model("plant", daily[plant], vm3).z),
        "index": volume.z_level_by_month(
            volume.fit_volume_model("index", volume.regional_index(daily, index_sites), vm3).z
        ),
    }

    summary = {
        "plant_site": plant,
        "index_sites": index_sites,
        "plant": model_summary(jv.plant),
        "index": model_summary(jv.index),
        "z_by_month_three_harmonics": z3,
        "z_correlation_plant_index": float(jv.plant.z.corr(jv.index.z)),
        "eligible_blocks_per_month": jv.eligible_blocks,
        "envelope_plant": jv.plant.envelope.round(4).tolist(),
        "envelope_index": jv.index.envelope.round(4).tolist(),
        "simulation": {
            k: cfg["simulation"][k]
            for k in (
                "n_paths",
                "seed",
                "block_half_window_days",
                "block_season_bounded",
                "burn_in_days",
            )
        },
    }
    strip = cfg["contract"]["strip_months"]
    hists = {"plant": jv.hist_plant, "index": jv.hist_index}
    validation_out = {
        "criterion": (
            f"two-sample KS per calendar month, fail if p < {cfg['validation']['ks_alpha']}"
        ),
        "failed_months": jv.failed_months,
        "block_bootstrap": model_validation(
            jv.fit_plant,
            jv.fit_index,
            {"plant": jv.sim_plant, "index": jv.sim_index},
            hists,
            strip,
        ),
        "ar_comparison": model_validation(
            jv.fit_plant_ar,
            jv.fit_index_ar,
            {"plant": jv.sim_plant_ar, "index": jv.sim_index_ar},
            hists,
            strip,
        ),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "volume_model.json").write_text(json.dumps(summary, indent=2) + "\n")
    (RESULTS_DIR / "volume_validation.json").write_text(json.dumps(validation_out, indent=2) + "\n")
    np.savez_compressed(
        PROCESSED_DIR / "sim_main.npz",
        plant=jv.sim_plant,
        index=jv.sim_index,
        plant_ar=jv.sim_plant_ar,
        index_ar=jv.sim_index_ar,
        hist_plant=jv.hist_plant.to_numpy(),
        hist_index=jv.hist_index.to_numpy(),
        years=jv.hist_plant.index.to_numpy(),
    )
    print(
        f"harmonics plant mean/var {jv.plant.n_harm_mean}/{jv.plant.n_harm_var}, "
        f"index {jv.index.n_harm_mean}/{jv.index.n_harm_var}"
    )
    print(f"eligible blocks per month: {jv.eligible_blocks}")
    print(f"failed months (block bootstrap): {jv.failed_months}")


if __name__ == "__main__":
    main()
