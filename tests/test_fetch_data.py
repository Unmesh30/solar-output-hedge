import json

import pandas as pd

from solarhedge import fetch, quality
from solarhedge.data import all_sites


def test_cache_path_ignores_parameter_order(tmp_path):
    a = fetch.cache_path(tmp_path, "https://x/api/price", {"a": 1, "b": 2})
    b = fetch.cache_path(tmp_path, "https://x/api/price", {"b": 2, "a": 1})
    assert a == b and a.name.startswith("price_")


def test_cached_response_makes_no_request(tmp_path, monkeypatch):
    url, params = "https://x/api/price", {"a": 1}
    fetch.cache_path(tmp_path, url, params).write_text(json.dumps({"ok": True}))

    def fail(*args, **kwargs):
        raise AssertionError("network called")

    monkeypatch.setattr(fetch.requests, "get", fail)
    data, _, from_cache = fetch.get_json(url, params, tmp_path)
    assert data == {"ok": True} and from_cache


def test_plant_listed_once_when_also_index_site():
    cfg = {
        "plant": {"name": "Bologna", "lat": 1, "lon": 2},
        "index_sites": [
            {"name": "Milan", "lat": 3, "lon": 4},
            {"name": "Bologna", "lat": 1, "lon": 2},
        ],
    }
    assert [s["name"] for s in all_sites(cfg)] == ["Bologna", "Milan"]


def test_hourly_gaps_counts_missing_hours():
    idx = pd.DatetimeIndex(["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 03:00"], tz="UTC")
    gaps = quality.hourly_gaps(idx)
    assert gaps["expected_hours"] == 4 and gaps["missing_hours"] == 1


def test_hours_per_local_day_on_dst_days():
    idx = pd.date_range("2023-03-25 23:00", "2023-03-26 21:59", freq="h", tz="UTC")
    assert quality.hours_per_local_day(idx) == {"23": 1}
