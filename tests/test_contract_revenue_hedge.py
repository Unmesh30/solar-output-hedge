import numpy as np
import pandas as pd
import pytest

from solarhedge import contract, hedge, revenue


def test_put_payoff_units():
    # 1000 kWp x 0.1 EUR/kWh x (100 - 90) kWh/kWp = 1000 EUR.
    payoff = contract.put_payoff(
        np.array([[90.0, 110.0]]), np.array([100.0, 100.0]), np.array([0.1, 0.1]), 1000.0
    )
    assert payoff.tolist() == [[1000.0, 0.0]]


def test_strikes_are_monthly_percentiles():
    hist = pd.DataFrame({m: np.arange(1.0, 20.0) for m in range(1, 13)})
    assert contract.strikes(hist, 0.2) == pytest.approx(
        np.full(12, np.quantile(np.arange(1, 20), 0.2))
    )


def test_premium_principles():
    p = contract.premiums(100.0, 50.0, [0.0, 0.1], [0.2])
    assert p == pytest.approx(
        {"ev_loading_0": 100.0, "ev_loading_0.1": 110.0, "sd_lambda_0.2": 110.0}
    )


def test_price_table_strip_sums_months():
    burn = np.tile(np.arange(12.0), (4, 1))
    table = contract.price_table(burn, burn, None, [4, 5, 6], [0.0], [])
    assert table["strip"]["burn"]["expected_payoff"] == pytest.approx(3 + 4 + 5)
    assert table["monthly"][3]["mc"]["expected_payoff"] == pytest.approx(3.0)


def test_risk_metrics_tail():
    x = np.arange(1.0, 101.0)
    m = hedge.risk_metrics(x, 0.05)
    assert m["var_level"] == pytest.approx(np.quantile(x, 0.05))
    assert m["cvar_level"] == pytest.approx(x[x <= m["var_level"]].mean())


def test_min_variance_ratio_recovers_linear_hedge():
    rng = np.random.default_rng(0)
    x = rng.exponential(1.0, (5000, 2))
    r = 100.0 - 2.0 * x
    assert hedge.min_variance_ratio(r, x) == pytest.approx(2.0)
    eff = hedge.effectiveness(
        np.column_stack([r] * 6), np.column_stack([x] * 6), np.zeros(12), 0.05, [1, 2]
    )
    assert eff["monthly_pooled"]["variance_reduction_ratio_opt"] == pytest.approx(1.0)


def test_hedged_revenue_is_net_of_premium():
    out = hedge.hedged_revenue(np.array([100.0]), np.array([10.0]), np.array([4.0]), 2.0)
    assert out.tolist() == [112.0]


def joint_hours():
    idx = pd.date_range("2020-06-01 00:00", periods=4, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "plant_kwh_per_kwp": [1.0, 3.0, 2.0, 0.0],
            "price_eur_mwh": [10.0, 20.0, 100.0, 50.0],
            "plant_gap_day": [False, False, False, False],
        },
        index=idx,
    )


def test_capture_price_is_output_weighted():
    cap = revenue.monthly_capture(joint_hours())["capture_eur_mwh"]
    assert cap.iloc[0] == pytest.approx((10 + 60 + 200) / 6.0)


def test_capture_skips_gap_days():
    j = joint_hours()
    j.loc[j.index[2], "plant_gap_day"] = True
    cap = revenue.monthly_capture(j)["capture_eur_mwh"]
    assert cap.iloc[0] == pytest.approx(70.0 / 4.0)


def test_monthly_revenue_and_tick():
    idx = pd.to_datetime(["2020-06-01", "2021-06-01"])
    rev = revenue.monthly_revenue(
        pd.Series([50.0, 150.0], index=idx),
        pd.Series([100.0, 100.0], index=idx),
        pd.Series([50.0, 100.0], index=idx),
        1000.0,
    )
    assert rev["revenue_eur"].tolist() == [5000.0, 15000.0]
    assert rev["capture_ratio"].tolist() == [1.0, 1.5]
    assert revenue.tick_by_month(rev).loc[6] == pytest.approx(20000.0 / 200000.0)


def test_capture_model_recovers_slope_and_bootstraps_years():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2010-01-01", periods=120, freq="MS")
    anom = pd.Series(rng.normal(0, 0.2, 120), index=idx)
    cap = pd.Series(50.0 + 10.0 * idx.month - 30.0 * anom.to_numpy(), index=idx)
    model = revenue.CaptureModel.fit(cap, anom)
    assert model.beta == pytest.approx(-30.0)
    assert model.alpha[0] == pytest.approx(60.0)
    sim, floored = model.simulate(np.zeros((10, 12)), np.random.default_rng(0))
    assert sim[0] == pytest.approx(50.0 + 10.0 * np.arange(1, 13))
    assert floored == 0.0
