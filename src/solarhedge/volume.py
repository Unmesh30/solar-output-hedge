"""Daily PV volume model (M1): clear-sky index, seasonal logit model and shock models.

For daily energy ``E_d`` (kWh/kWp) the model is

    k_d = clip(E_d / C(doy), low, high)              clear-sky index
    y_d = logit(k_d) = mu(doy) + sigma(doy) * z_d    seasonal mean and volatility

``mu`` and ``sigma**2`` are Fourier series in the day of year; the number of
harmonics of each is chosen by BIC. ``z_d`` is the standardised daily residual.

Two ways to simulate ``z``:

- **Monthly block bootstrap (main).** Each simulated month is one block of
  consecutive historical ``z`` values whose start date lies within a window around
  the same calendar date, in any year. Month-long cloudy or sunny spells survive,
  which a daily model cannot reproduce.
- **AR(p) with resampled daily innovations (comparison).** ``z_d = phi_1 z_{d-1} +
  ... + e_d``, with ``p`` chosen by BIC. Its memory is a few days, so it understates
  the spread of monthly totals.

Several series (plant and index) are always simulated from the same historical
dates, which keeps their joint behaviour and therefore the basis risk.

29 February is removed throughout, so every year has 365 days and every February
28; ``doy`` runs from 1 to 365.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from solarhedge import pvgis

DAYS = 365
# Month of each day of a 365-day year (1..12), used to sum simulated days to months.
MONTH_OF_DAY = pd.date_range("2023-01-01", "2023-12-31", freq="D").month.to_numpy()


def drop_feb29(s: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Remove 29 February so that every year has 365 days."""
    idx = s.index
    return s[~((idx.month == 2) & (idx.day == 29))]


def day_of_year_365(index: pd.DatetimeIndex) -> np.ndarray:
    """Day of year 1..365 with 29 February removed (later leap-year days shift by one)."""
    shift = (index.is_leap_year & (index.month > 2)).astype(int)
    return np.asarray(index.day_of_year - shift)


def clear_sky_envelope(
    daily: pd.Series, quantile: float, half_width: int, smooth_days: int
) -> np.ndarray:
    """Clear-sky envelope C(doy) as a smoothed high quantile of daily energy.

    For each day of year, the quantile is taken over all years and all days within
    ``half_width`` days (circularly), which gives roughly 19 x 15 values per estimate.
    A circular moving average then removes the remaining day-to-day noise.
    """
    doy = day_of_year_365(daily.index)
    values = daily.to_numpy()
    env = np.empty(DAYS)
    for d in range(1, DAYS + 1):
        dist = np.abs((doy - d + DAYS // 2) % DAYS - DAYS // 2)
        env[d - 1] = np.nanquantile(values[dist <= half_width], quantile)
    pad = smooth_days // 2
    padded = np.r_[env[-pad:], env, env[:pad]]
    return np.convolve(padded, np.ones(smooth_days) / smooth_days, mode="valid")


def logit(p: np.ndarray) -> np.ndarray:
    """Log-odds ``log(p / (1 - p))``."""
    return np.log(p / (1.0 - p))


def expit(x: np.ndarray) -> np.ndarray:
    """Inverse of :func:`logit`."""
    return 1.0 / (1.0 + np.exp(-x))


def fourier_design(doy: np.ndarray, n_harmonics: int) -> np.ndarray:
    """Design matrix ``[1, cos(2 pi j doy / 365), sin(2 pi j doy / 365)]`` for j = 1..K."""
    doy = np.asarray(doy, dtype=float)
    cols = [np.ones_like(doy)]
    for j in range(1, n_harmonics + 1):
        angle = 2.0 * np.pi * j * doy / DAYS
        cols += [np.cos(angle), np.sin(angle)]
    return np.column_stack(cols)


def ols(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares coefficients of ``y`` on ``x`` using only rows without NaN."""
    ok = ~np.isnan(y) & ~np.isnan(x).any(axis=1)
    coef, *_ = np.linalg.lstsq(x[ok], y[ok], rcond=None)
    return coef


def ols_bic(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares BIC, ``n log(RSS / n) + k log(n)``, on rows without NaN."""
    ok = ~np.isnan(y)
    coef, *_ = np.linalg.lstsq(x[ok], y[ok], rcond=None)
    rss = float(np.sum((y[ok] - x[ok] @ coef) ** 2))
    n = int(ok.sum())
    return n * np.log(rss / n) + x.shape[1] * np.log(n)


def select_harmonics(
    doy: np.ndarray, y: np.ndarray, candidates: list[int]
) -> tuple[int, dict[int, float]]:
    """Number of Fourier harmonics (among ``candidates``) with the lowest BIC."""
    bic = {k: ols_bic(fourier_design(doy, k), y) for k in candidates}
    return min(bic, key=bic.get), bic


def lag_matrix(z: np.ndarray, p: int) -> np.ndarray:
    """Columns ``z_{t-1}, ..., z_{t-p}`` aligned with ``z_t`` (NaN where unavailable)."""
    out = np.full((len(z), p), np.nan)
    for i in range(1, p + 1):
        out[i:, i - 1] = z[:-i]
    return out


def fit_ar(z: np.ndarray, max_p: int) -> tuple[np.ndarray, dict[int, float], np.ndarray]:
    """Fit AR(p) without intercept by least squares and choose p by BIC.

    Gap days are NaN, so the regression uses only days whose value and lags are all
    observed. BIC is compared on one common sample (days usable for ``max_p`` lags)
    so that every order is judged on the same data; the chosen order is then refitted
    on all days usable for it. Returns the coefficients, the BIC by order and the
    residual series (NaN where undefined).
    """
    lags = lag_matrix(z, max_p)
    common = ~np.isnan(z) & ~np.isnan(lags).any(axis=1)
    n = int(common.sum())
    bic = {}
    for p in range(max_p + 1):
        if p == 0:
            rss = float(np.sum(z[common] ** 2))
        else:
            x = lags[common, :p]
            coef, *_ = np.linalg.lstsq(x, z[common], rcond=None)
            rss = float(np.sum((z[common] - x @ coef) ** 2))
        bic[p] = n * np.log(rss / n) + p * np.log(n)
    p_best = min(bic, key=bic.get)
    if p_best == 0:
        return np.zeros(0), bic, z.copy()
    x = lags[:, :p_best]
    coef = ols(x, z)
    resid = z - x @ coef
    return coef, bic, resid


@dataclass
class VolumeModel:
    """Fitted M1 model for one daily energy series."""

    name: str
    envelope: np.ndarray
    clip: tuple[float, float]
    n_harm_mean: int
    n_harm_var: int
    mean_coef: np.ndarray
    var_coef: np.ndarray
    ar_coef: np.ndarray
    bic: dict[int, float]
    residuals: pd.Series
    z: pd.Series = field(repr=False)
    var_floor_days: int = 0
    harmonic_bic: dict[str, dict[int, float]] = field(default_factory=dict)

    def mu(self, doy: np.ndarray) -> np.ndarray:
        """Seasonal mean of logit(k) on day of year ``doy``."""
        return fourier_design(doy, self.n_harm_mean) @ self.mean_coef

    def sigma(self, doy: np.ndarray) -> np.ndarray:
        """Seasonal standard deviation of logit(k) on day of year ``doy``."""
        var = fourier_design(doy, self.n_harm_var) @ self.var_coef
        return np.sqrt(np.maximum(var, self._var_floor))

    @property
    def _var_floor(self) -> float:
        # Guards against a non-positive fitted variance; the fit reports whether it binds.
        return 0.01 * float(self.var_coef[0])


def fit_volume_model(name: str, daily: pd.Series, params: dict) -> VolumeModel:
    """Fit the M1 model to a daily energy series (kWh/kWp, NaN on gap days)."""
    daily = drop_feb29(daily)
    doy = day_of_year_365(daily.index)
    env = clear_sky_envelope(
        daily,
        params["envelope_quantile"],
        params["envelope_half_width"],
        params["envelope_smooth_days"],
    )
    clip = (params["clip_low"], params["clip_high"])
    k = np.clip(daily.to_numpy() / env[doy - 1], *clip)
    y = logit(k)
    candidates = params["harmonic_candidates"]
    k_mean, bic_mean = select_harmonics(doy, y, candidates)
    mean_coef = ols(fourier_design(doy, k_mean), y)
    dev = y - fourier_design(doy, k_mean) @ mean_coef
    k_var, bic_var = select_harmonics(doy, dev**2, candidates)
    var_coef = ols(fourier_design(doy, k_var), dev**2)
    model = VolumeModel(
        name=name,
        envelope=env,
        clip=clip,
        n_harm_mean=k_mean,
        n_harm_var=k_var,
        mean_coef=mean_coef,
        var_coef=var_coef,
        ar_coef=np.zeros(0),
        bic={},
        residuals=pd.Series(dtype=float),
        z=pd.Series(dtype=float),
        harmonic_bic={"mean": bic_mean, "variance": bic_var},
    )
    raw_var = fourier_design(np.arange(1, DAYS + 1), k_var) @ var_coef
    model.var_floor_days = int(np.sum(raw_var < model._var_floor))
    z = dev / model.sigma(doy)
    ar_coef, bic, resid = fit_ar(z, params["max_ar_order"])
    model.ar_coef, model.bic = ar_coef, bic
    model.z = pd.Series(z, index=daily.index, name=name)
    model.residuals = pd.Series(resid, index=daily.index, name=name)
    return model


def simulate_monthly_ar(
    models: list[VolumeModel], n_paths: int, seed: int, burn_in: int
) -> np.ndarray:
    """Comparison model: simulate one year with AR(p) shocks; return monthly totals.

    Returns an array of shape ``(len(models), n_paths, 12)`` in kWh/kWp. Innovations
    for all models come from the same randomly drawn historical day (only days on
    which every model has a residual), so the simulated series keep the historical
    cross-correlation of their shocks. Residuals are centred so that the AR process
    has mean zero.
    """
    rng = np.random.default_rng(seed)
    resid = pd.concat([m.residuals for m in models], axis=1).dropna().to_numpy()
    resid = resid - resid.mean(axis=0)
    n_series = len(models)
    max_p = max(len(m.ar_coef) for m in models)
    # Ring of the last max_p values of z per series, most recent first.
    state = np.zeros((n_series, n_paths, max(max_p, 1)))
    doy_all = np.arange(1, DAYS + 1)
    mu = np.array([m.mu(doy_all) for m in models])
    sigma = np.array([m.sigma(doy_all) for m in models])
    env = np.array([m.envelope for m in models])
    lo = np.array([m.clip[0] for m in models])[:, None]
    hi = np.array([m.clip[1] for m in models])[:, None]
    monthly = np.zeros((n_series, n_paths, 12))
    for step in range(burn_in + DAYS):
        shocks = resid[rng.integers(0, len(resid), size=n_paths)].T
        z_new = shocks.copy()
        for s, m in enumerate(models):
            p = len(m.ar_coef)
            if p:
                z_new[s] += state[s, :, :p] @ m.ar_coef
        if max_p:
            state = np.concatenate([z_new[:, :, None], state[:, :, :-1]], axis=2)
        if step < burn_in:
            continue
        d = step - burn_in
        y = mu[:, d, None] + sigma[:, d, None] * z_new
        k = np.clip(expit(y), lo, hi)
        monthly[:, :, MONTH_OF_DAY[d] - 1] += env[:, d, None] * k
    return monthly


MONTH_FIRST_DOY = np.array([int(np.argmax(MONTH_OF_DAY == m)) + 1 for m in range(1, 13)])
MONTH_LENGTH = np.bincount(MONTH_OF_DAY, minlength=13)[1:]


def standardised_matrix(models: list[VolumeModel]) -> pd.DataFrame:
    """Standardised residuals ``z`` of several models side by side (same dates)."""
    frame = pd.concat([m.z for m in models], axis=1)
    if len(frame) != len(models[0].z):
        raise ValueError("Models were fitted on different dates")
    return frame


# Meteorological seasons: DJF, MAM, JJA, SON.
SEASON_OF_MONTH = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0])


def eligible_block_starts(
    z: pd.DataFrame, month: int, half_window: int, season_bounded: bool = False
) -> np.ndarray:
    """Positions where a block for calendar ``month`` may start.

    A start is eligible if its day of year lies within ``half_window`` days
    (circularly) of the month's first day and the whole block of the month's length
    has a value for every series (blocks touching a satellite-gap day are skipped).
    """
    n_days = MONTH_LENGTH[month - 1]
    doy = day_of_year_365(z.index)
    dist = np.abs((doy - MONTH_FIRST_DOY[month - 1] + DAYS // 2) % DAYS - DAYS // 2)
    invalid = np.r_[0, np.cumsum(z.isna().any(axis=1).to_numpy())]
    starts = np.arange(len(z) - n_days + 1)
    complete = invalid[starts + n_days] - invalid[starts] == 0
    ok = (dist[starts] <= half_window) & complete
    if season_bounded:
        # The whole block must lie in the target month's meteorological season.
        season = SEASON_OF_MONTH[z.index.month.to_numpy() - 1]
        other = np.r_[0, np.cumsum(season != SEASON_OF_MONTH[month - 1])]
        ok &= other[starts + n_days] - other[starts] == 0
    return starts[ok]


def simulate_monthly_blocks(
    models: list[VolumeModel],
    n_paths: int,
    seed: int,
    half_window: int,
    season_bounded: bool = False,
) -> tuple[np.ndarray, list[int]]:
    """Main model: simulate monthly totals with a monthly block bootstrap of ``z``.

    For every path and calendar month one eligible historical block is drawn
    uniformly; all models use the same block (same dates). Each block value is
    rescaled with the seasonal mean and volatility of the target day, back-
    transformed to energy and summed. Months are drawn independently of each other.
    Returns monthly totals of shape ``(len(models), n_paths, 12)`` (kWh/kWp) and the
    number of eligible blocks per month.
    """
    rng = np.random.default_rng(seed)
    z = standardised_matrix(models)
    z_values = z.to_numpy()
    doy_all = np.arange(1, DAYS + 1)
    mu = np.array([m.mu(doy_all) for m in models])
    sigma = np.array([m.sigma(doy_all) for m in models])
    env = np.array([m.envelope for m in models])
    lo = np.array([m.clip[0] for m in models])
    hi = np.array([m.clip[1] for m in models])
    monthly = np.zeros((len(models), n_paths, 12))
    n_eligible = []
    for month in range(1, 13):
        starts = eligible_block_starts(z, month, half_window, season_bounded)
        n_eligible.append(len(starts))
        n_days = MONTH_LENGTH[month - 1]
        days = MONTH_FIRST_DOY[month - 1] - 1 + np.arange(n_days)
        pos = rng.choice(starts, size=n_paths)[:, None] + np.arange(n_days)
        block = z_values[pos]  # paths x days x series
        for s in range(len(models)):
            y = mu[s, days] + sigma[s, days] * block[:, :, s]
            k = np.clip(expit(y), lo[s], hi[s])
            monthly[s, :, month - 1] = (env[s, days] * k).sum(axis=1)
    return monthly, n_eligible


def z_level_by_month(z: pd.Series) -> dict:
    """Mean and SD of standardised residuals by calendar month, with tests of equal means.

    If the seasonal mean fits, every month's mean is close to 0 and its SD close to 1.
    One-way ANOVA and Kruskal-Wallis test whether the monthly means differ.
    """
    valid = z.dropna()
    groups = [valid[valid.index.month == m].to_numpy() for m in range(1, 13)]
    return {
        "mean": [float(g.mean()) for g in groups],
        "sd": [float(g.std(ddof=1)) for g in groups],
        "n": [len(g) for g in groups],
        "max_abs_mean": float(max(abs(g.mean()) for g in groups)),
        "anova_p": float(stats.f_oneway(*groups).pvalue),
        "kruskal_p": float(stats.kruskal(*groups).pvalue),
    }


def historical_monthly(daily: pd.Series) -> pd.DataFrame:
    """Historical monthly totals (years x calendar months) with 29 February removed.

    Gap days are filled with the mean of the month's valid days, as in Phase 2.
    """
    monthly = pvgis.monthly_energy(drop_feb29(daily))["kwh_per_kwp"]
    return pivot_year_month(monthly)


def pivot_year_month(monthly: pd.Series) -> pd.DataFrame:
    """Reshape a monthly series into a years x months (1..12) table."""
    frame = pd.DataFrame(
        {"year": monthly.index.year, "month": monthly.index.month, "v": monthly.to_numpy()}
    )
    return frame.pivot(index="year", columns="month", values="v")


def regional_index(daily: pd.DataFrame, sites: list[str]) -> pd.Series:
    """Equal-weight mean of the given sites' daily energy; missing if any site is missing."""
    return daily[sites].mean(axis=1, skipna=False)
