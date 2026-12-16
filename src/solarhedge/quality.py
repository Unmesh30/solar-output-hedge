"""Data-quality summaries for the PVGIS and price series."""

from __future__ import annotations

from typing import Any

import pandas as pd


def hourly_gaps(index: pd.DatetimeIndex) -> dict[str, int]:
    """Count missing and duplicated hours in a UTC hourly index."""
    full = pd.date_range(index.min(), index.max(), freq="h")
    return {
        "expected_hours": len(full),
        "present_hours": int(index.nunique()),
        "missing_hours": len(full.difference(index)),
        "duplicate_hours": int(index.duplicated().sum()),
    }


def hours_per_local_day(index: pd.DatetimeIndex, tz: str = "Europe/Rome") -> dict[str, int]:
    """Distribution of hour counts per local day.

    A complete series has 24 hours on normal days, 23 on the spring
    daylight-saving day and 25 on the autumn one.
    """
    local = index.tz_convert(tz)
    counts = pd.Series(1, index=local).groupby(local.date).sum()
    return {str(k): int(v) for k, v in counts.value_counts().sort_index().items()}


def peak_sun_hour_by_month(h_sun: pd.Series) -> dict[str, int]:
    """UTC hour with the highest mean sun height in each calendar month.

    If the time stamps were local time, the peak would move by one hour between
    winter and summer; a fixed hour near solar noon in UTC confirms UTC stamps.
    """
    table = h_sun.groupby([h_sun.index.month, h_sun.index.hour]).mean().unstack()
    return {str(m): int(h) for m, h in table.idxmax(axis=1).items()}


def pvgis_site_summary(raw: dict[str, Any], hourly: pd.DataFrame) -> dict[str, Any]:
    """Coverage, configuration and plausibility numbers for one PVGIS site."""
    annual = hourly["kwh_per_kwp"].groupby(hourly.index.year).sum()
    mounting = raw["inputs"]["mounting_system"]["fixed"]
    return {
        "radiation_db": raw["inputs"]["meteo_data"]["radiation_db"],
        "year_min": raw["inputs"]["meteo_data"]["year_min"],
        "year_max": raw["inputs"]["meteo_data"]["year_max"],
        "elevation_m": raw["inputs"]["location"]["elevation"],
        "optimal_slope_deg": mounting["slope"]["value"],
        "optimal_azimuth_deg": mounting["azimuth"]["value"],
        **hourly_gaps(hourly.index),
        "reconstructed_share": float((hourly["Int"] == 1).mean()),
        "negative_power_hours": int((hourly["P"] < 0).sum()),
        "max_power_w_per_kwp": float(hourly["P"].max()),
        "annual_kwh_per_kwp_mean": round(float(annual.mean()), 1),
        "annual_kwh_per_kwp_min": round(float(annual.min()), 1),
        "annual_kwh_per_kwp_max": round(float(annual.max()), 1),
        "peak_sun_hour_utc_by_month": peak_sun_hour_by_month(hourly["H_sun"]),
    }


def price_summary(hourly: pd.Series) -> dict[str, Any]:
    """Coverage and range of the hourly price series."""
    valid = hourly.dropna()
    return {
        "first_utc": str(hourly.index.min()),
        "last_utc": str(hourly.index.max()),
        **hourly_gaps(hourly.index),
        "nan_values": int(hourly.isna().sum()),
        "hours_per_local_day": hours_per_local_day(valid.index),
        "min_eur_mwh": float(valid.min()),
        "max_eur_mwh": float(valid.max()),
        "negative_hours": int((valid < 0).sum()),
        "zero_hours": int((valid == 0).sum()),
        "annual_mean_eur_mwh": {
            str(y): round(float(v), 2) for y, v in valid.groupby(valid.index.year).mean().items()
        },
    }
