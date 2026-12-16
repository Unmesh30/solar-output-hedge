"""Build tidy hourly, daily and monthly datasets and the data-quality summary.

Outputs (gitignored, under ``data/processed/``):
- ``pv_hourly.csv.gz``: kWh/kWp per site and the regional index, by UTC hour.
- ``pv_daily.csv``, ``pv_monthly.csv``: the same summed to local days and months;
  satellite-gap days are missing in the daily file and filled in the monthly one.
- ``pv_monthly_gap_days.csv``: number of gap days per month and series.
- ``prices_hourly.csv.gz``: IT-North day-ahead price (EUR/MWh), by UTC hour.
- ``prices_monthly.csv``: baseload (simple hourly) mean price and hour count per month.
- ``joint_hourly.csv.gz``: plant and index output with the price for hours with both,
  and a flag for hours on plant satellite-gap days.

Committed summary: ``results/data_quality.json``.
"""

from __future__ import annotations

import json

import pandas as pd

from solarhedge import pvgis, quality
from solarhedge.config import PROCESSED_DIR, RESULTS_DIR, load_config
from solarhedge.data import all_sites, load_prices, site_response

INDEX = "index"


def main() -> None:
    cfg = load_config()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    plant = cfg["plant"]["name"]
    index_names = [s["name"] for s in cfg["index_sites"]]

    site_summaries, columns, gaps = {}, {}, {}
    for site in all_sites(cfg):
        raw = site_response(site, cfg)
        hourly = pvgis.parse_hourly(raw)
        site_summaries[site["name"]] = {"lat": site["lat"], "lon": site["lon"]}
        site_summaries[site["name"]].update(quality.pvgis_site_summary(raw, hourly))
        columns[site["name"]] = hourly["kwh_per_kwp"]
        gaps[site["name"]] = pvgis.gap_days(hourly["H_sun"])
    pv = pd.DataFrame(columns)
    # Equal-weight average of the index sites, as the contract's underlying.
    pv[INDEX] = pv[index_names].mean(axis=1)
    pv.to_csv(PROCESSED_DIR / "pv_hourly.csv.gz")

    last_day = pd.Timestamp(f"{common_last_year(site_summaries)}-12-31")
    daily = pd.DataFrame({c: pvgis.daily_energy(pv[c]) for c in pv.columns})
    # The last UTC hour of the series falls on the next local day; drop that stub.
    daily = daily.loc[:last_day]
    # Satellite gaps are zero-filled by PVGIS; treat those days as missing. The
    # index is missing when any of its sites is.
    for name, days in gaps.items():
        daily.loc[daily.index.isin(days), name] = float("nan")
    daily.loc[daily[index_names].isna().any(axis=1), INDEX] = float("nan")
    monthly_parts = {c: pvgis.monthly_energy(daily[c]) for c in daily.columns}
    monthly = pd.DataFrame({c: m["kwh_per_kwp"] for c, m in monthly_parts.items()})
    gap_counts = pd.DataFrame({c: m["gap_days"] for c, m in monthly_parts.items()})
    daily.to_csv(PROCESSED_DIR / "pv_daily.csv")
    monthly.to_csv(PROCESSED_DIR / "pv_monthly.csv")
    gap_counts.to_csv(PROCESSED_DIR / "pv_monthly_gap_days.csv")
    for name, days in gaps.items():
        days = days[days <= last_day]
        site_summaries[name]["gap_days"] = len(days)
        site_summaries[name]["gap_dates"] = [d.strftime("%Y-%m-%d") for d in days]

    prices, licences = load_prices(cfg)
    prices.to_csv(PROCESSED_DIR / "prices_hourly.csv.gz")
    local = prices.tz_convert("Europe/Rome")
    month_key = local.index.tz_localize(None).to_period("M")
    prices_monthly = pd.DataFrame(
        {
            "baseload_eur_mwh": local.groupby(month_key).mean(),
            "n_hours": local.groupby(month_key).count(),
        }
    )
    prices_monthly.index = prices_monthly.index.to_timestamp()
    prices_monthly.index.name = "month"
    prices_monthly.to_csv(PROCESSED_DIR / "prices_monthly.csv")

    joint = pd.concat(
        [pv[plant].rename("plant_kwh_per_kwp"), pv[INDEX].rename("index_kwh_per_kwp"), prices],
        axis=1,
        join="inner",
    ).dropna()
    # Flag hours on plant satellite-gap days: their output is zero-filled, not real.
    joint_days = pd.DatetimeIndex(joint.index.tz_convert("Europe/Rome").date)
    joint["plant_gap_day"] = joint_days.isin(gaps[plant])
    joint.to_csv(PROCESSED_DIR / "joint_hourly.csv.gz")

    in_price_window = pv.loc[prices.index.min() : prices.index.max(), plant]
    unpriced = in_price_window[~in_price_window.index.isin(joint.index)]
    summary = {
        "pvgis_sites": site_summaries,
        "index_sites": index_names,
        "plant_site": plant,
        "pv_daily": {
            "first_date": str(daily.index.min().date()),
            "last_date": str(daily.index.max().date()),
            "n_days": len(daily),
        },
        "pv_daily_missing": {c: int(daily[c].isna().sum()) for c in daily.columns},
        "pv_monthly": {
            "n_months": len(monthly),
            "max_gap_days_in_a_month": {c: int(gap_counts[c].max()) for c in gap_counts},
            "months_with_gaps": {c: int((gap_counts[c] > 0).sum()) for c in gap_counts},
        },
        "prices": {
            "source": "Energy-Charts /v2/price, bzn=" + cfg["energy_charts"]["bzn"],
            "licences": sorted(set(licences)),
            **quality.price_summary(prices),
        },
        "joint_hourly": {
            "first_utc": str(joint.index.min()),
            "last_utc": str(joint.index.max()),
            "n_hours": len(joint),
            "n_hours_on_plant_gap_days": int(joint["plant_gap_day"].sum()),
            "plant_energy_share_without_price": round(
                float(unpriced.sum() / in_price_window.sum()), 6
            ),
        },
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "data_quality.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["prices"], indent=2))
    print(json.dumps(summary["joint_hourly"], indent=2))


def common_last_year(site_summaries: dict[str, dict]) -> int:
    """Last year covered by every PVGIS site."""
    return min(s["year_max"] for s in site_summaries.values())


if __name__ == "__main__":
    main()
