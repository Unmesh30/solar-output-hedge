import numpy as np
import pandas as pd
import pytest

from solarhedge import sites, validation


def test_holm_adjustment():
    assert validation.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_ljung_box_white_noise_not_rejected():
    rng = np.random.default_rng(0)
    out = validation.ljung_box(pd.Series(rng.standard_normal(5000)), 10, 0)
    assert out["df"] == 10 and out["p_value"] > 0.01


def test_ljung_box_detects_autocorrelation():
    rng = np.random.default_rng(0)
    e = rng.standard_normal(5000)
    z = np.convolve(e, [1.0, 0.8], mode="valid")
    assert validation.ljung_box(pd.Series(z), 10, 0)["p_value"] < 1e-6


def test_monthly_fit_passes_when_distributions_match():
    rng = np.random.default_rng(1)
    hist = pd.DataFrame(rng.normal(100, 10, (19, 12)), columns=range(1, 13))
    sim = rng.normal(100, 10, (20000, 12))
    rows = validation.monthly_fit(hist, sim, [0.5], 0.05)
    assert len(rows) == 12
    assert sum(r["pass"] for r in rows) >= 11


def test_monthly_fit_fails_when_simulation_too_narrow():
    rng = np.random.default_rng(1)
    hist = pd.DataFrame(rng.normal(100, 10, (19, 12)), columns=range(1, 13))
    sim = rng.normal(100, 2, (20000, 12))
    rows = validation.monthly_fit(hist, sim, [0.5], 0.05)
    # With 19 historical values KS has limited power, so not every month rejects.
    assert sum(not r["pass"] for r in rows) >= 10
    assert all(r["sim_sd"] < 0.3 * r["hist_sd"] for r in rows)


def test_haversine_one_degree_latitude():
    assert sites.haversine_km(44.0, 11.0, 45.0, 11.0) == pytest.approx(111.19, abs=0.1)


def test_index_variants():
    cfg = {
        "plant": {"name": "P", "lat": 44.0, "lon": 11.0},
        "index_sites": [
            {"name": "far", "lat": 46.0, "lon": 11.0},
            {"name": "near", "lat": 44.1, "lon": 11.0},
            {"name": "mid", "lat": 45.0, "lon": 11.0},
        ],
    }
    v = sites.index_variants(cfg, [1, 2])
    assert v["nearest_1"] == ["near"]
    assert v["nearest_2"] == ["near", "mid"]
    assert v[sites.MAIN_INDEX] == ["far", "near", "mid"]
    assert v["with_plant"] == ["far", "near", "mid", "P"]
