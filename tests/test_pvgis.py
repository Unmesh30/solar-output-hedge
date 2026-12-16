import pandas as pd
import pytest

from solarhedge import pvgis


def make_response(records, p_units="W", peak_units="kW", peak_power=1.0):
    return {
        "inputs": {"pv_module": {"peak_power": peak_power}},
        "meta": {
            "inputs": {"pv_module": {"variables": {"peak_power": {"units": peak_units}}}},
            "outputs": {"hourly": {"variables": {"P": {"units": p_units}}}},
        },
        "outputs": {"hourly": records},
    }


def rec(time, p):
    return {"time": time, "P": p, "G(i)": 0.0, "H_sun": 0.0, "T2m": 0.0, "WS10m": 0.0, "Int": 0.0}


def test_watts_to_kwh_per_kwp():
    df = pvgis.parse_hourly(make_response([rec("20200601:1110", 1000.0)]))
    assert df["kwh_per_kwp"].iloc[0] == pytest.approx(1.0)


def test_peak_power_normalisation():
    df = pvgis.parse_hourly(make_response([rec("20200601:1110", 1000.0)], peak_power=2.0))
    assert df["kwh_per_kwp"].iloc[0] == pytest.approx(0.5)


def test_unexpected_units_raise():
    with pytest.raises(ValueError):
        pvgis.parse_hourly(make_response([rec("20200601:1110", 1.0)], p_units="kW"))


def test_timestamp_is_utc_hour_start():
    df = pvgis.parse_hourly(make_response([rec("20200601:1110", 1.0)]))
    assert df.index[0] == pd.Timestamp("2020-06-01 11:00", tz="UTC")


def hourly_ones(start_local, end_local):
    idx = pd.date_range(
        pd.Timestamp(start_local, tz="Europe/Rome"),
        pd.Timestamp(end_local, tz="Europe/Rome"),
        freq="h",
        inclusive="left",
    ).tz_convert("UTC")
    return pd.Series(1.0, index=idx)


@pytest.mark.parametrize(
    "day,expected",
    [("2023-03-26", 23.0), ("2023-10-29", 25.0), ("2023-06-15", 24.0)],
)
def test_daily_sum_handles_dst(day, expected):
    nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    daily = pvgis.daily_energy(hourly_ones(day, nxt))
    assert list(daily.index) == [pd.Timestamp(day)]
    assert daily.iloc[0] == pytest.approx(expected)


def test_monthly_sum():
    daily = pd.Series(1.0, index=pd.date_range("2023-01-01", "2023-03-31", freq="D"))
    monthly = pvgis.monthly_energy(daily)
    assert monthly["kwh_per_kwp"].tolist() == [31.0, 28.0, 31.0]
    assert monthly.index[1] == pd.Timestamp("2023-02-01")


def test_monthly_sum_scales_over_gap_days():
    daily = pd.Series(2.0, index=pd.date_range("2023-04-01", "2023-04-30", freq="D"))
    daily.iloc[[3, 4]] = float("nan")
    monthly = pvgis.monthly_energy(daily)
    assert monthly["kwh_per_kwp"].iloc[0] == pytest.approx(60.0)
    assert monthly["gap_days"].iloc[0] == 2


def test_gap_day_detected_from_missing_sun_height():
    # Ends at local midnight so the last local day is complete.
    idx = pd.date_range("2020-06-01", "2023-06-02 21:00", freq="h", tz="UTC")
    h_sun = pd.Series((idx.hour >= 4) & (idx.hour <= 18), index=idx, dtype=float)
    h_sun.loc["2021-06-02 06:00":"2021-06-02 12:00"] = 0.0
    gaps = pvgis.gap_days(h_sun)
    assert list(gaps) == [pd.Timestamp("2021-06-02")]
