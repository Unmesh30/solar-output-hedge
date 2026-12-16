"""Phase 3 validation figures for the volume model (M1).

Reads ``results/volume_model.json``, ``results/volume_validation.json``,
``data/processed/pv_daily.csv`` and ``data/processed/sim_main.npz``.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from solarhedge import plotting, volume
from solarhedge.config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR, load_config
from solarhedge.data import load_daily

NAMES = {"plant": "Plant (Bologna)", "index": "Regional index (6 sites)"}


def envelope_figure(daily, model: dict, plant: str) -> None:
    """Daily plant energy by day of year with the clear-sky envelope."""
    s = volume.drop_feb29(daily[plant]).dropna()
    doy = volume.day_of_year_365(s.index)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.scatter(
        doy,
        s.to_numpy(),
        s=4,
        color=plotting.SERIES[0],
        alpha=0.25,
        lw=0,
        label="Daily energy, 2005-2023",
    )
    ax.plot(
        np.arange(1, 366),
        model["envelope_plant"],
        color=plotting.SERIES[1],
        label="Clear-sky envelope C(doy): smoothed 95th percentile",
    )
    ax.set(
        title="Daily PV energy and clear-sky envelope, Bologna",
        xlabel="Day of year",
        ylabel="Energy (kWh/kWp per day)",
        xlim=(1, 365),
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2, markerscale=4)
    plotting.save(fig, FIGURES_DIR / "m1_clear_sky_envelope.png", plotting.PVGIS_SOURCE)


def acf_figure(model: dict) -> None:
    """ACF of the standardised series z and of the AR residuals, plant and index."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, key in zip(axes, ("plant", "index"), strict=True):
        m, ar = model[key], model[key]["ar_comparison"]
        lags = np.arange(1, len(m["acf_z"]))
        band = 1.96 / np.sqrt(ar["n_residual_days"])
        ax.axhspan(-band, band, color=plotting.BAND, label="95 % band for white noise")
        ax.plot(
            lags,
            m["acf_z"][1:],
            marker="o",
            ms=4,
            color=plotting.SERIES[0],
            label="Standardised z (resampled in blocks)",
        )
        ax.plot(
            lags,
            ar["acf_residuals"][1:],
            marker="o",
            ms=4,
            color=plotting.SERIES[1],
            label=f"AR({ar['order']}) residuals (comparison model)",
        )
        ax.axhline(0, color=plotting.TEXT_MUTED, lw=0.8)
        ax.set(title=NAMES[key], xlabel="Lag (days)")
    axes[0].set_ylabel("Autocorrelation")
    axes[0].legend(loc="upper right")
    fig.suptitle("Autocorrelation of the daily logit clear-sky index", fontsize=14)
    plotting.save(fig, FIGURES_DIR / "m1_residual_acf.png", plotting.PVGIS_SOURCE)


def monthly_figure(val: dict, sim: dict) -> None:
    """Simulated 5-95 % and 25-75 % ranges vs historical monthly totals, per month."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    for ax, key in zip(axes, ("plant", "index"), strict=True):
        s, h = sim[key], sim[f"hist_{key}"]
        x = np.arange(1, 13)
        q = np.quantile(s, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
        ax.vlines(x, q[0], q[4], color=plotting.SERIES[1], lw=2, label="Simulated 5-95 %")
        ax.vlines(
            x, q[1], q[3], color=plotting.SERIES[1], lw=8, alpha=0.5, label="Simulated 25-75 %"
        )
        ax.scatter(x, q[2], marker="_", s=300, color=plotting.SERIES[1], label="Simulated median")
        jitter = np.linspace(-0.25, 0.25, h.shape[0])
        for j in range(12):
            ax.scatter(
                x[j] + jitter,
                h[:, j],
                s=16,
                color=plotting.SERIES[0],
                zorder=3,
                label="Historical year" if j == 0 else None,
            )
        failed = [r for r in val["block_bootstrap"][key]["months"] if not r["pass"]]
        note = "; ".join(
            f"{plotting.MONTH_LABELS[r['month'] - 1]} fails KS at 5 % (p = {r['ks_p']:.3f})"
            for r in failed
        )
        title = NAMES[key] + (f": {note}" if note else ": all months pass KS at 5 %")
        ax.set(title=title, ylabel="Monthly energy (kWh/kWp)")
    axes[1].set_xticks(np.arange(1, 13), plotting.MONTH_LABELS)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=4)
    fig.suptitle(
        "Monthly block bootstrap vs historical monthly totals (50,000 paths; 19 years)",
        fontsize=14,
    )
    plotting.save(fig, FIGURES_DIR / "m1_monthly_validation.png", plotting.PVGIS_SOURCE)


def spread_figure(val: dict) -> None:
    """Simulated / historical SD of monthly totals, block bootstrap vs AR comparison."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.5), sharex=True, sharey=True)
    x = np.arange(1, 13)
    models = (
        ("block_bootstrap", "Monthly block bootstrap (main)"),
        ("ar_comparison", "AR(1) daily model (comparison)"),
    )
    for ax, key in zip(axes, ("plant", "index"), strict=True):
        for i, (model, label) in enumerate(models):
            ax.bar(
                x + (i - 0.5) * 0.38,
                val[model][key]["sd_ratio_sim_to_hist"],
                width=0.36,
                color=plotting.SERIES[i],
                label=label,
            )
        ax.axhline(1.0, color=plotting.TEXT, lw=1.2)
        short = {"block_bootstrap": "block", "ar_comparison": "AR(1)"}
        ratios = ", ".join(
            f"{short[m]} {val[m][key]['apr_sep']['sd_ratio_sim_to_hist']:.2f}" for m, _ in models
        )
        ax.set(
            title=f"{NAMES[key]}; April-September total: {ratios}",
            ylabel="Simulated SD / historical SD",
        )
    axes[1].set_xticks(x, plotting.MONTH_LABELS)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=2)
    fig.suptitle("Spread of simulated monthly totals relative to history (1 = equal)", fontsize=14)
    plotting.save(fig, FIGURES_DIR / "m1_spread_ratio.png", plotting.PVGIS_SOURCE)


def main() -> None:
    plotting.apply_style()
    plant = load_config("data.yaml")["plant"]["name"]
    model = json.loads((RESULTS_DIR / "volume_model.json").read_text())
    val = json.loads((RESULTS_DIR / "volume_validation.json").read_text())
    sim = dict(np.load(PROCESSED_DIR / "sim_main.npz"))
    envelope_figure(load_daily(), model, plant)
    acf_figure(model)
    monthly_figure(val, sim)
    spread_figure(val)


if __name__ == "__main__":
    main()
