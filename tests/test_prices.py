import pandas as pd
import pytest

from solarhedge import prices


def response(stamps, values, unit="EUR / MWh", licence="CC BY 4.0 (...) from X"):
    return {
        "unit": unit,
        "license": licence,
        "data": [
            {"timestamp": t, "values": {"day_ahead_price": v}}
            for t, v in zip(stamps, values, strict=True)
        ],
    }


def test_dst_spring_offsets_give_consecutive_utc_hours():
    # Local 02:00 does not exist on 2023-03-26; the offset change keeps UTC regular.
    stamps = ["2023-03-26T01:00:00+01:00", "2023-03-26T03:00:00+02:00"]
    s = prices.parse_prices(response(stamps, [10.0, 20.0]))
    assert s.index[1] - s.index[0] == pd.Timedelta("1h")


def test_dst_autumn_repeated_local_hour_is_kept():
    stamps = ["2023-10-29T02:00:00+02:00", "2023-10-29T02:00:00+01:00"]
    s = prices.parse_prices(response(stamps, [10.0, 20.0]))
    assert s.index.is_unique and len(s) == 2


def test_quarter_hours_average_to_hourly():
    stamps = [f"2025-10-01T12:{m:02d}:00+02:00" for m in (0, 15, 30, 45)]
    s = prices.to_hourly(prices.parse_prices(response(stamps, [10.0, 20.0, 30.0, 40.0])))
    assert len(s) == 1
    assert s.iloc[0] == pytest.approx(25.0)
    assert s.index[0] == pd.Timestamp("2025-10-01 10:00", tz="UTC")


def test_hourly_input_unchanged():
    stamps = ["2020-01-01T00:00:00+01:00", "2020-01-01T01:00:00+01:00"]
    s = prices.parse_prices(response(stamps, [1.0, 2.0]))
    pd.testing.assert_series_equal(prices.to_hourly(s), s, check_freq=False)


def test_restricted_licence_rejected():
    with pytest.raises(ValueError):
        prices.check_licence(response([], [], licence="private and internal use only"))


def test_unexpected_unit_rejected():
    with pytest.raises(ValueError):
        prices.parse_prices(response([], [], unit="EUR / kWh"))
