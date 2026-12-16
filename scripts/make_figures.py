"""Phase 4 figures: output profile and distributions, price-volume link, hedged
revenue distributions and the premium table.

Reads ``data/processed/`` (daily output, simulations) and ``results/`` (revenue,
premiums, hedge effectiveness).
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from solarhedge import plotting, volume
from solarhedge.config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR, load_config
from solarhedge.data import load_daily

PRICE_SOURCE = (
    "Data: PVGIS-SARAH3, © European Union, JRC; IT-North day-ahead prices: Energy-Charts.info "
    "(CC BY 4.0, Bundesnetzagentur | SMARD.de); own calculations."
)


def output_profile(daily: pd.DataFrame, plant: str, index_sites: list[str]) -> None:
    """Mean daily energy by day of year with the plant's 10-90 % range."""
    d = volume.drop_feb29(daily)
    doy = volume.day_of_year_365(d.index)
    plant_s = pd.Series(d[plant].to_numpy(), index=doy)
    index_s = pd.Series(volume.regional_index(d, index_sites).to_numpy(), index=doy)
    g = plant_s.groupby(level=0)
    x = np.arange(1, 366)

    def smooth(v: pd.Series) -> np.ndarray:
        # Circular 7-day moving average; single days carry only 19 values each.
        a = v.to_numpy()
        return np.convolve(np.r_[a[-3:], a, a[:3]], np.ones(7) / 7, mode="valid")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.fill_between(
        x,
        smooth(g.quantile(0.1)),
        smooth(g.quantile(0.9)),
        color=plotting.BAND,
        label="Plant, 10-90 % of years",
    )
    ax.plot(x, smooth(g.mean()), color=plotting.SERIES[0], label="Plant (Bologna), mean")
    ax.plot(
        x,
        smooth(index_s.groupby(level=0).mean()),
        color=plotting.SERIES[1],
        lw=1.5,
        label="Regional index (6 sites), mean",
    )
    ticks = volume.MONTH_FIRST_DOY
    ax.set_xticks(ticks, plotting.MONTH_LABELS)
    ax.set(
        title="Seasonal output profile, 2005-2023 (7-day moving average)",
        xlabel="Day of year",
        ylabel="Energy (kWh/kWp per day)",
        xlim=(1, 365),
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3)
    plotting.save(fig, FIGURES_DIR / "seasonal_output_profile.png", plotting.PVGIS_SOURCE)


def monthly_distributions(sim: dict, strike: list[float]) -> None:
    """Historical monthly totals per calendar month (plant and index) with the strike."""
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(1, 13)
    for i, (key, label) in enumerate(
        (("hist_plant", "Plant (Bologna)"), ("hist_index", "Regional index (6 sites)"))
    ):
        data = [sim[key][:, m] for m in range(12)]
        bp = ax.boxplot(
            data,
            positions=x + (i - 0.5) * 0.36,
            widths=0.3,
            patch_artist=True,
            showfliers=True,
            medianprops={"color": plotting.TEXT},
            flierprops={"markersize": 4},
        )
        for box in bp["boxes"]:
            box.set(facecolor=plotting.SERIES[i], alpha=0.75, edgecolor=plotting.TEXT_MUTED)
        ax.plot([], [], color=plotting.SERIES[i], lw=8, alpha=0.75, label=label)
    ax.scatter(
        x + 0.18,
        strike,
        marker="_",
        s=500,
        color=plotting.TEXT,
        zorder=4,
        label="Put strike: 20th percentile of the index",
    )
    ax.set_xticks(x, plotting.MONTH_LABELS)
    ax.set(
        title="Monthly output distributions, 19 years (2005-2023)",
        ylabel="Monthly energy (kWh/kWp)",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncols=3)
    plotting.save(fig, FIGURES_DIR / "monthly_output_distributions.png", plotting.PVGIS_SOURCE)


def price_volume(rev: pd.DataFrame, corr: dict) -> None:
    """Monthly volume anomaly vs capture price and vs capture ratio, 2015-2023."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    late = rev.index.year >= 2021
    for ax, col, ylabel, key in (
        (axes[0], "capture_eur_mwh", "Capture price (EUR/MWh)", "capture_price"),
        (axes[1], "capture_ratio", "Capture price / baseload price", "capture_ratio"),
    ):
        for i, (mask, label) in enumerate(((~late, "2015-2020"), (late, "2021-2023"))):
            ax.scatter(
                rev["volume_anomaly"][mask] * 100,
                rev[col][mask],
                s=28,
                color=plotting.SERIES[i],
                label=label,
                edgecolor="white",
                lw=0.6,
            )
        c = corr[key]
        ax.set(
            title=f"Pearson r = {c['pearson']:.2f} (p = {c['pearson_p']:.2f}), n = {c['n']}",
            xlabel="Plant output anomaly vs calendar-month mean (%)",
            ylabel=ylabel,
        )
    axes[1].axhline(1.0, color=plotting.TEXT_MUTED, lw=1)
    axes[0].legend(loc="upper left")
    fig.suptitle("Monthly price-volume link, IT-North, 2015-2023", fontsize=14)
    plotting.save(fig, FIGURES_DIR / "price_volume_scatter.png", PRICE_SOURCE)


def revenue_distributions(seasons: dict, eff: dict) -> None:
    """Simulated April-September revenue, unhedged vs hedged, under both lenses."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    titles = {
        "volume_only": "Volume only (fixed expected price)",
        "actual_prices": "Actual-price lens (simulated capture prices)",
    }
    for ax, lens in zip(axes, ("volume_only", "actual_prices"), strict=True):
        e = eff["lenses"][lens]["simulation"]["apr_sep"]
        series = (
            ("unhedged", "Unhedged", plotting.SERIES[0], "-"),
            ("ratio_1", "Hedged, ratio 1", plotting.SERIES[1], "-"),
            (
                "ratio_opt",
                f"Hedged, ratio {e['opt_ratio']:.2f} (min. variance)",
                plotting.SERIES[2],
                "--",
            ),
        )
        data = [seasons[f"{lens}_{k}"] / 1000.0 for k, *_ in series]
        bins = np.linspace(min(a.min() for a in data), max(a.max() for a in data), 90)
        for (k, label, color, ls), a in zip(series, data, strict=True):
            m = e[k]
            ax.hist(
                a,
                bins=bins,
                histtype="step",
                lw=2,
                color=color,
                ls=ls,
                density=True,
                label=f"{label}: SD {m['sd'] / 1000:.2f}k, CVaR {m['cvar_level'] / 1000:.1f}k",
            )
        ax.set(title=titles[lens], xlabel="April-September revenue, 1 MWp (thousand EUR)")
        ax.set_yticks([])
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=1)
    axes[0].set_ylabel("Density")
    fig.suptitle(
        "Simulated seasonal revenue net of premium (50,000 paths, put at 20th percentile)",
        fontsize=14,
    )
    plotting.save(fig, FIGURES_DIR / "revenue_distributions.png", PRICE_SOURCE)


def premium_table(table: pd.DataFrame) -> None:
    """Monthly and strip premiums at the main strike as a table figure."""
    cols = {
        "month": "Contract",
        "strike_kwh_per_kwp": "Strike\n(kWh/kWp)",
        "tick_eur_per_mwh": "Tick\n(EUR/MWh)",
        "burn_expected_eur": "Burn\nE[payoff] (EUR)",
        "burn_se_eur": "Burn SE\n(EUR)",
        "mc_expected_eur": "MC block\nE[payoff] (EUR)",
        "mc_ar_expected_eur": "MC AR(1)\nE[payoff] (EUR)",
        "mc_premium_10pct_eur": "Premium\nMC +10 % (EUR)",
        "mc_premium_sd_0.2_eur": "Premium MC\nE+0.2 SD (EUR)",
    }
    t = table[list(cols)].copy()
    cells = []
    for _, r in t.iterrows():
        row = [r["month"]]
        for c in list(cols)[1:]:
            row.append("" if pd.isna(r[c]) else f"{r[c]:,.1f}" if "kwh" in c else f"{r[c]:,.0f}")
        cells.append(row)
    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.axis("off")
    tab = ax.table(cellText=cells, colLabels=list(cols.values()), loc="center", cellLoc="right")
    tab.auto_set_font_size(False)
    tab.set_fontsize(11)
    tab.scale(1, 1.55)
    for (row, _col), cell in tab.get_celld().items():
        cell.set_edgecolor(plotting.GRID)
        if row == 0:
            cell.set_text_props(color=plotting.TEXT, weight="bold")
            cell.set_height(cell.get_height() * 1.6)
        if row == len(cells):
            cell.set_text_props(weight="bold")
    ax.set_title(
        "Put premiums for a 1 MWp plant, strike = 20th percentile of the 6-site index",
        fontsize=14,
    )
    plotting.save(fig, FIGURES_DIR / "premium_table.png", PRICE_SOURCE)


def main() -> None:
    plotting.apply_style()
    data_cfg, cfg = load_config("data.yaml"), load_config("model.yaml")
    plant = data_cfg["plant"]["name"]
    index_sites = [s["name"] for s in data_cfg["index_sites"]]
    sim = dict(np.load(PROCESSED_DIR / "sim_main.npz"))
    prem = json.loads((RESULTS_DIR / "premiums.json").read_text())
    q = str(cfg["contract"]["strike_quantile"])
    rev = pd.read_csv(RESULTS_DIR / "revenue_monthly.csv", index_col=0, parse_dates=True)
    corr = json.loads((RESULTS_DIR / "revenue.json").read_text())["correlation_volume_anomaly_vs"]
    eff = json.loads((RESULTS_DIR / "hedge_effectiveness.json").read_text())
    seasons = dict(np.load(PROCESSED_DIR / "hedge_sim.npz"))

    output_profile(load_daily(), plant, index_sites)
    monthly_distributions(sim, prem["by_strike"][q]["strike_kwh_per_kwp"])
    price_volume(rev, corr)
    revenue_distributions(seasons, eff)
    premium_table(pd.read_csv(RESULTS_DIR / "premiums.csv"))


if __name__ == "__main__":
    main()
