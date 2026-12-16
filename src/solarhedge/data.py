"""Download-or-load helpers that turn cached API responses into tidy series.

Every function goes through ``fetch.get_json``, so with a filled cache nothing is
requested from the network.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from solarhedge import prices, pvgis
from solarhedge.config import PROCESSED_DIR, RAW_DIR
from solarhedge.fetch import get_json


def site_response(site: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Return the raw PVGIS response for one site (cached under ``data/raw/pvgis``)."""
    params = pvgis.pvgis_params(site["lat"], site["lon"], cfg["pvgis"]["params"])
    data, _, _ = get_json(
        cfg["pvgis"]["url"], params, RAW_DIR / "pvgis", cfg["pvgis"]["min_interval_s"]
    )
    return data


def all_sites(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Plant site plus index sites, without duplicates (the plant may be an index site)."""
    sites = {cfg["plant"]["name"]: cfg["plant"]}
    for s in cfg["index_sites"]:
        sites.setdefault(s["name"], s)
    return list(sites.values())


def price_response(year: int, cfg: dict[str, Any]) -> dict[str, Any]:
    """Return the raw Energy-Charts response for one calendar year (local days)."""
    ec = cfg["energy_charts"]
    params = prices.price_params(ec["bzn"], f"{year}-01-01", f"{year}-12-31")
    data, _, _ = get_json(ec["url"], params, RAW_DIR / "energy_charts", ec["min_interval_s"])
    return data


def load_prices(cfg: dict[str, Any]) -> tuple[pd.Series, list[str]]:
    """Hourly day-ahead prices for all configured years, plus each response's licence."""
    years = range(cfg["energy_charts"]["start_year"], cfg["energy_charts"]["end_year"] + 1)
    parts, licences = [], []
    for year in years:
        data = price_response(year, cfg)
        licences.append(prices.check_licence(data))
        parts.append(prices.to_hourly(prices.parse_prices(data)))
    s = pd.concat(parts).sort_index()
    # Yearly requests do not overlap, but drop any repeated hour defensively.
    return s[~s.index.duplicated()], licences


def load_daily() -> pd.DataFrame:
    """Daily kWh/kWp per site from ``data/processed/pv_daily.csv`` (NaN on gap days)."""
    return pd.read_csv(PROCESSED_DIR / "pv_daily.csv", index_col=0, parse_dates=True)
