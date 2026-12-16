"""PVGIS ``seriescalc`` requests, parsing and aggregation to energy per kWp.

PVGIS returns hourly PV power ``P`` in W for a system of ``peak_power`` kW. The
metadata labels the series "hourly averages", so the energy produced in that hour
is ``P`` Wh, and ``P / 1000 / peak_power`` is the energy in kWh per kWp.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

LOCAL_TZ = "Europe/Rome"


def pvgis_params(lat: float, lon: float, base: dict[str, Any]) -> dict[str, Any]:
    """Return ``seriescalc`` query parameters for one site."""
    return dict(base, lat=lat, lon=lon)


def check_units(data: dict[str, Any]) -> None:
    """Fail loudly if the response does not report P in W and peak power in kW.

    The kWh/kWp conversion relies on both; a silent change in units would scale
    every volume in the project.
    """
    p_units = data["meta"]["outputs"]["hourly"]["variables"]["P"]["units"]
    peak_units = data["meta"]["inputs"]["pv_module"]["variables"]["peak_power"]["units"]
    if p_units != "W" or peak_units != "kW":
        raise ValueError(f"Unexpected PVGIS units: P in {p_units!r}, peak power in {peak_units!r}")


def parse_hourly(data: dict[str, Any]) -> pd.DataFrame:
    """Parse the hourly records into a frame indexed by the UTC start of each hour.

    PVGIS time stamps look like ``20050101:0010``. They are UTC (checked in the
    data-quality step against the sun-height field), and the minutes mark the
    satellite observation time within the hour, so each value is assigned to the
    hour that starts at ``HH:00``.
    """
    check_units(data)
    df = pd.DataFrame(data["outputs"]["hourly"])
    stamp = pd.to_datetime(df.pop("time"), format="%Y%m%d:%H%M", utc=True)
    df.index = pd.DatetimeIndex(stamp.dt.floor("h"), name="time_utc")
    peak_kw = float(data["inputs"]["pv_module"]["peak_power"])
    df["kwh_per_kwp"] = df["P"] / 1000.0 / peak_kw
    if df.index.has_duplicates:
        raise ValueError("Duplicate hours in PVGIS series")
    return df


def daily_energy(hourly: pd.Series, tz: str = LOCAL_TZ) -> pd.Series:
    """Sum hourly kWh/kWp to local calendar days.

    Local days keep the volume series aligned with the day-ahead market, which
    trades local delivery days. Days are labelled by their local date.
    """
    local = hourly.tz_convert(tz)
    daily = local.groupby(local.index.date).sum()
    daily.index = pd.DatetimeIndex(daily.index, name="date")
    return daily


def gap_days(h_sun: pd.Series, tz: str = LOCAL_TZ, tolerance_h: int = 1) -> pd.DatetimeIndex:
    """Local days on which the satellite record is incomplete.

    PVGIS fills hours without satellite data with zeros for every field, including
    the sun height, so a gap shows up as fewer sunlit hours (``H_sun > 0``) than on
    the same day of year in other years. A day is flagged when it has more than
    ``tolerance_h`` sunlit hours fewer than the median for its day of year; the
    tolerance absorbs the one-day shift of leap years.
    """
    local = h_sun.tz_convert(tz)
    sunlit = (local > 0).groupby(local.index.date).sum()
    sunlit.index = pd.DatetimeIndex(sunlit.index, name="date")
    typical = sunlit.groupby(sunlit.index.day_of_year).transform("median")
    return sunlit.index[sunlit < typical - tolerance_h]


def monthly_energy(daily: pd.Series) -> pd.DataFrame:
    """Monthly kWh/kWp from daily values that may contain missing (gap) days.

    Gap days are filled with the mean of the valid days of the same month, which is
    the same as scaling the valid-day sum to the full month. Returns the monthly
    total and the number of gap days, labelled by the first day of the month.
    """
    by_month = daily.groupby(daily.index.to_period("M"))
    out = pd.DataFrame(
        {
            "kwh_per_kwp": by_month.mean() * by_month.size(),
            "gap_days": by_month.size() - by_month.count(),
        }
    )
    out.index = out.index.to_timestamp()
    out.index.name = "month"
    return out
