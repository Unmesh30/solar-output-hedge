import numpy as np
import pandas as pd
import pytest

from solarhedge import volume


def test_day_of_year_skips_feb29():
    idx = pd.DatetimeIndex(["2020-02-28", "2020-03-01", "2021-03-01", "2020-12-31"])
    assert volume.day_of_year_365(idx).tolist() == [59, 60, 60, 365]


def test_drop_feb29():
    s = pd.Series(1.0, index=pd.date_range("2020-02-27", "2020-03-02"))
    assert len(volume.drop_feb29(s)) == 4


def test_logit_expit_inverse():
    p = np.array([0.01, 0.3, 0.99])
    assert volume.expit(volume.logit(p)) == pytest.approx(p)


def test_fourier_fit_recovers_coefficients():
    doy = np.arange(1, 366)
    design = volume.fourier_design(doy, 2)
    coef = np.array([1.0, 0.5, -0.2, 0.1, 0.05])
    assert design.shape == (365, 5)
    assert volume.ols(design, design @ coef) == pytest.approx(coef)


def test_lag_matrix_alignment():
    lags = volume.lag_matrix(np.array([1.0, 2.0, 3.0]), 2)
    assert np.isnan(lags[0]).all()
    assert lags[2].tolist() == [2.0, 1.0]


def simulate_ar1(phi, n, seed=0):
    rng = np.random.default_rng(seed)
    z = np.zeros(n)
    e = rng.standard_normal(n)
    for t in range(1, n):
        z[t] = phi * z[t - 1] + e[t]
    return z


def test_fit_ar_recovers_ar1_and_bic_picks_order_one():
    z = simulate_ar1(0.5, 20000)
    coef, bic, resid = volume.fit_ar(z, 5)
    assert min(bic, key=bic.get) == 1
    assert coef[0] == pytest.approx(0.5, abs=0.02)
    assert np.nanstd(resid) == pytest.approx(1.0, abs=0.02)


def test_fit_ar_skips_gaps():
    z = simulate_ar1(0.5, 20000)
    z[1000:1010] = np.nan
    coef, _, resid = volume.fit_ar(z, 3)
    assert coef[0] == pytest.approx(0.5, abs=0.02)
    assert np.isnan(resid[1000:1011]).all()


def test_envelope_of_constant_series_is_constant():
    s = pd.Series(2.0, index=pd.date_range("2005-01-01", "2007-12-31"))
    env = volume.clear_sky_envelope(s, 0.95, 7, 15)
    assert env.shape == (365,)
    assert env == pytest.approx(2.0)


def deterministic_model(level=0.0):
    """A model with zero volatility, so simulation is the seasonal mean only."""
    days = pd.date_range("2021-01-01", periods=50)
    return volume.VolumeModel(
        name="m",
        envelope=np.full(365, 4.0),
        clip=(0.01, 0.99),
        n_harm_mean=0,
        n_harm_var=0,
        mean_coef=np.array([level]),
        var_coef=np.array([1e-12]),
        ar_coef=np.array([0.5]),
        bic={},
        residuals=pd.Series(0.0, index=days),
        z=pd.Series(0.0, index=days),
    )


def test_simulation_without_noise_returns_seasonal_mean():
    # logit(k) = 0 -> k = 0.5 -> 2 kWh/kWp per day.
    sim = volume.simulate_monthly_ar([deterministic_model()], n_paths=3, seed=1, burn_in=10)
    assert sim.shape == (1, 3, 12)
    assert sim[0, 0, 0] == pytest.approx(31 * 2.0)
    assert sim[0, 0, 1] == pytest.approx(28 * 2.0)


def make_noisy_model(seed):
    rng = np.random.default_rng(seed)
    m = deterministic_model()
    m.var_coef = np.array([0.5])
    m.residuals = pd.Series(rng.standard_normal(50), index=m.residuals.index)
    return m


def test_simulation_is_reproducible_and_joint_draws_share_days():
    a, b = make_noisy_model(3), make_noisy_model(3)
    s1 = volume.simulate_monthly_ar([a, b], n_paths=100, seed=7, burn_in=20)
    s2 = volume.simulate_monthly_ar([a, b], n_paths=100, seed=7, burn_in=20)
    assert np.array_equal(s1, s2)
    # Identical models fed the same historical day's residuals give identical paths.
    assert np.array_equal(s1[0], s1[1])


def test_regional_index_missing_if_any_site_missing():
    daily = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, np.nan]})
    assert volume.regional_index(daily, ["a", "b"]).tolist()[0] == 2.0
    assert np.isnan(volume.regional_index(daily, ["a", "b"]).iloc[1])


def test_historical_monthly_shape():
    s = pd.Series(1.0, index=pd.date_range("2019-01-01", "2020-12-31"))
    hist = volume.historical_monthly(s)
    assert hist.shape == (2, 12)
    assert hist.loc[2020, 2] == pytest.approx(28.0)


def test_select_harmonics_prefers_true_order():
    rng = np.random.default_rng(0)
    doy = np.tile(np.arange(1, 366), 20)
    y = volume.fourier_design(doy, 1) @ np.array([0.0, 1.0, 0.5]) + rng.normal(0, 0.5, doy.size)
    best, bic = volume.select_harmonics(doy, y, [1, 3])
    assert best == 1 and set(bic) == {1, 3}


def block_model(name, values, index):
    m = deterministic_model()
    m.name = name
    m.var_coef = np.array([1.0])
    m.z = pd.Series(values, index=index)
    return m


def test_eligible_block_starts_window_and_gaps():
    index = volume.drop_feb29(pd.Series(0.0, index=pd.date_range("2005-01-01", "2007-12-31"))).index
    z = pd.DataFrame({"a": np.zeros(len(index))}, index=index)
    starts = volume.eligible_block_starts(z, month=6, half_window=0)
    # Only 1 June of each year can start a June block when the window is zero.
    assert [index[s].strftime("%m-%d") for s in starts] == ["06-01"] * 3
    z.iloc[starts[1] + 5, 0] = np.nan
    assert len(volume.eligible_block_starts(z, month=6, half_window=0)) == 2


def test_block_bootstrap_uses_same_dates_and_reproduces_block():
    index = volume.drop_feb29(pd.Series(0.0, index=pd.date_range("2005-01-01", "2006-12-31"))).index
    rng = np.random.default_rng(2)
    values = rng.standard_normal(len(index))
    a, b = block_model("a", values, index), block_model("b", values, index)
    sim, n = volume.simulate_monthly_blocks([a, b], n_paths=50, seed=3, half_window=10)
    assert sim.shape == (2, 50, 12) and len(n) == 12
    # Identical models on the same dates give identical totals.
    assert np.array_equal(sim[0], sim[1])
    again, _ = volume.simulate_monthly_blocks([a, b], n_paths=50, seed=3, half_window=10)
    assert np.array_equal(sim, again)


def test_block_bootstrap_with_zero_window_draws_historical_months():
    index = volume.drop_feb29(pd.Series(0.0, index=pd.date_range("2005-01-01", "2006-12-31"))).index
    rng = np.random.default_rng(4)
    m = block_model("a", rng.standard_normal(len(index)), index)
    sim, _ = volume.simulate_monthly_blocks([m], n_paths=200, seed=5, half_window=0)
    # Rebuild each year's January total from its own z values: the simulation can
    # only produce those two numbers.
    doy = np.arange(31)
    expected = set()
    for year in (2005, 2006):
        z = m.z[f"{year}-01-01" : f"{year}-01-31"].to_numpy()
        k = np.clip(volume.expit(m.mu(doy + 1) + m.sigma(doy + 1) * z), 0.01, 0.99)
        expected.add(round(float((m.envelope[doy] * k).sum()), 8))
    assert {round(v, 8) for v in sim[0, :, 0]} == expected


def test_z_level_by_month_flags_level_shift():
    idx = pd.date_range("2005-01-01", "2010-12-31")
    rng = np.random.default_rng(6)
    z = pd.Series(rng.standard_normal(len(idx)), index=idx)
    assert volume.z_level_by_month(z)["anova_p"] > 0.01
    z[z.index.month == 11] += 0.5
    out = volume.z_level_by_month(z)
    assert out["anova_p"] < 1e-3 and out["max_abs_mean"] > 0.4


def test_season_bounded_blocks_stay_in_season():
    index = volume.drop_feb29(pd.Series(0.0, index=pd.date_range("2005-01-01", "2007-12-31"))).index
    z = pd.DataFrame({"a": np.zeros(len(index))}, index=index)
    free = volume.eligible_block_starts(z, month=9, half_window=30)
    bounded = volume.eligible_block_starts(z, month=9, half_window=30, season_bounded=True)
    # September (SON) blocks may not start in August when bounded to the season.
    assert any(index[s].month == 8 for s in free)
    assert all(index[s].month in (9, 10) for s in bounded)
    assert all(index[s + 29].month in (9, 10, 11) for s in bounded)
