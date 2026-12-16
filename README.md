# solar-output-hedge

Pricing a monthly put on a regional PV-output index to hedge the revenue of a 1 MWp solar plant near Bologna that sells at the Italian North-zone day-ahead price.

## Summary

This project prices monthly European puts on a six-site Po Valley PV-output index, with Bologna as the plant site, and measures how much revenue risk they remove for a 1 MWp plant. The strike is the 20th percentile of each month's index, and the April–September strip is the sum of the six monthly puts.

- **Premium.** The strip's expected payoff is EUR 657 by burn analysis (standard error EUR 182) and EUR 742 by Monte Carlo, a gap of 0.47 burn SE.
- **Volume risk removed.** With volume risk only, the strip removes 35.2 % of the variance of April–September revenue at one contract per kWp, and 43.1 % at the minimum-variance ratio of 1.75 (net of a premium with a 10 % loading).
- **AR(1) underprices.** A daily AR(1) weather model, the textbook choice, prices the strip at EUR 617, which is 0.83 of the block-bootstrap price. For all twelve monthly puts together the ratio is 0.67. A daily model forgets cloudy spells within days, so it produces too few bad months.
- **Actual prices.** Once actual IT-North prices are included, the same strip removes only 0.3 % of monthly revenue variance. Revenue risk is then dominated by price-level shocks (April–September SD EUR 78,970, against EUR 2,203 from volume alone). Annual revenue ranges from EUR 49,160 in 2020 to EUR 435,584 in 2022. A volume put cannot hedge that.
- **Basis risk.** The index correlates with the plant at 0.90 (monthly anomalies, R² 0.81). It loses 14.7 % of the seasonal risk reduction that a put on the plant's own output would achieve.

## Question and motivation

A PV plant's revenue is volume × price, and both are uncertain. Weather derivatives written on a regional index, rather than on the plant's own meter, avoid moral hazard but leave basis risk. This project asks three questions:

1. How much monthly and seasonal revenue risk comes from low-sun periods?
2. What is a fair price for a monthly put on a regional PV-output index, and how much risk does it remove after paying the premium?
3. Sunny hours tend to have lower prices (cannibalisation). How much does this price–volume link already hedge the plant, and what does it do to the best hedge ratio?

## Data

| Source | Use | Coverage |
|---|---|---|
| PVGIS v5.3 `seriescalc` (European Commission, Joint Research Centre), radiation database PVGIS-SARAH3 | Hourly output of a 1 kWp system (14 % losses, optimal fixed tilt) at the plant and six index sites | 2005–2023 |
| Energy-Charts API `/v2/price`, `bzn=IT-North` (Fraunhofer ISE) | Hourly day-ahead price | 2015-01-05 to 2023-12-31 |

- **PVGIS.** Source acknowledged as requested by the provider: Photovoltaic Geographic Information System (PVGIS) of the European Commission Joint Research Centre, https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en. "Data and calculations based on PVGIS – © European Union, Joint Research Centre". PVGIS states that "the information provided by PVGIS is free and there are no restrictions on its use".
- **Energy-Charts.** Source: Energy-Charts.info. Every IT-North price response carries the licence field:

  > CC BY 4.0 (creativecommons.org/licenses/by/4.0) from Bundesnetzagentur | SMARD.de

  The SMARD terms of use state that the licensing of wholesale prices is under examination (the HEDWIG proceedings), and the pipeline stops if a response carries any other licence.
- **Site coordinates** come from the GeoNames gazetteer (geonames.org, CC BY 4.0); the IDs are in `configs/data.yaml`.
- **Not in the repository.** Raw downloads are cached under `data/raw/` and are not part of the repository. Only code and derived summaries are committed.

## Method

**Volume model** (`src/solarhedge/volume.py`).
- Daily energy `E_d` (kWh/kWp, 29 February removed) is divided by a clear-sky envelope `C(doy)`: a smoothed 95th percentile by day of year. This gives the clear-sky index `k = E/C`, clipped to [0.01, 0.99].
- The model works on `y = logit(k)`, with a seasonal mean and a seasonal variance written as Fourier series. BIC chose 3 harmonics over 4 for both.
- The standardised residuals `z` show no remaining level difference by calendar month (ANOVA p = 0.43 plant, p = 0.71 index).

**Why the block bootstrap.**
- The first model was a daily AR(1) on `z` (lag-1 coefficient 0.38 plant, 0.43 index). Its simulated monthly totals were too narrow: the median ratio of simulated to historical SD was 0.76 (plant) and 0.81 (index). Plant November failed the KS test (p = 0.020).
- The main model is therefore a **monthly block bootstrap**. Each simulated month is one run of consecutive historical `z` values whose start date lies within ±15 days of the same calendar date, in any of the 19 years. That gives at least 446 candidate blocks per month instead of 19 historical months.
- The block is rescaled with the target days' seasonal mean and spread, then back-transformed.
- The plant and the index always use the same block (same dates), which keeps their joint behaviour and the basis risk.
- Settings: 50,000 one-year paths, fixed seed.

**Choosing the block window** (`results/window_selection.json`).

| Window | September index SD ratio |
|---|---|
| ±30 days | 1.32 |
| ±15 days | 1.18 |
| ±30 days within the season | 1.45 |
| ±15 days within the season | 1.36 |

- Rule: every month must pass the KS check, and among those windows the one with the September index spread ratio closest to 1 wins. That is ±15 days.
- Keeping blocks inside the meteorological season makes September worse, because its blocks then come from October.

**Contract** (`src/solarhedge/contract.py`).
- Payoff: `1000 kWp × tick_m × max(K_m − I_m, 0)`. `I_m` is the monthly total of the equal-weight index of Milan, Turin, Brescia, Verona, Padua and Parma, with the plant's own site excluded.
- `K_m` is the 20th percentile of `I_m` over 2005–2023 (10th and 30th as sensitivities).
- `tick_m` is the plant's output-weighted capture price for that calendar month over 2015–2023, so the payoff approximates lost revenue.

**Pricing.**
- Burn analysis: the average historical payoff over 19 years.
- Monte Carlo: block bootstrap as the main model, AR(1) for comparison.
- Premium principles: expected payoff × (1 + loading) with loadings of 0, 10 and 20 %, and the standard-deviation principle E + λ·SD with λ = 0.1 and 0.2.

**Revenue and hedging** (`src/solarhedge/revenue.py`, `hedge.py`).
- Monthly revenue = monthly energy × output-weighted capture price.
- Hedged revenue = `R + h (payoff − premium)`, with premium = Monte Carlo expected payoff × 1.10.
- Two lenses:
  - **(i) Volume only:** `R = 1000 × tick_m × E_m`.
  - **(ii) Actual prices:** history 2015–2023. The simulation uses capture price = calendar-month mean + slope × volume anomaly + a residual resampled by whole historical years.
- Risk measures: SD, the 5 % VaR level (5 % quantile of revenue) and CVaR (mean revenue at or below it).
- The minimum-variance ratio `h*` is the slope of the revenue shortfall on the put payoff.
- Basis risk is measured against a put written on the plant's own output.

## Results

**Premiums** (20th-percentile strike, 1 MWp; `results/premiums.csv`):

![Premium table](figures/premium_table.png)

- Over all twelve months the puts' expected payoff is EUR 1,656 by burn and EUR 1,779 by Monte Carlo.
- The strip premium with a 10 % loading is EUR 817.
- **September** is still the month where the two methods differ most: EUR 46 by burn against EUR 141 by Monte Carlo (3.0 burn SE). This is because the simulated September index is wider than history (SD ratio 1.18). Burn analysis is the benchmark there.

**Volume model validation** (`results/volume_validation.json`).
- Simulated and historical monthly totals agree in every calendar month (KS test at 5 %).
- Median spread ratio: 0.93 (plant) and 0.94 (index). April–September totals: 0.96 and 0.93.
- Annual totals are too narrow (0.70 and 0.72), because months are drawn independently.

![Monthly validation](figures/m1_monthly_validation.png)
![Spread ratio, block bootstrap vs AR(1)](figures/m1_spread_ratio.png)

**Hedge effectiveness, volume only** (April–September, simulation; `results/hedge_effectiveness.json`).
- The SD of seasonal revenue falls from EUR 2,203 to EUR 1,773 at ratio 1.
- The 5 % VaR level rises from EUR 72,776 to EUR 73,584, and the CVaR level from EUR 71,781 to EUR 72,906.
- Mean revenue moves from EUR 76,524 to EUR 76,449: that is the premium loading.
- Pooled over months, the puts remove 28.9 % of monthly revenue variance at ratio 1 and 37.6 % at `h*` = 1.93.
- `h*` exceeds 1 because the put pays only in the lower tail, while revenue varies across the whole distribution.

![Revenue distributions](figures/revenue_distributions.png)

**Actual prices and the price–volume link** (`results/revenue.json`).
- The plant's overall capture ratio for 2015–2023 is 0.972.
- Monthly volume anomalies are essentially uncorrelated with the capture price (r = -0.02). They are weakly negatively correlated with the capture ratio (r = -0.19, p = 0.054), which is consistent with cannibalisation.
- The capture-price model explains little (R² 0.035).
- So the price–volume link provides almost no natural hedge here. Under lens (ii) the strip removes 0.0 % of seasonal revenue variance, because price-level risk (2021–2023) dominates and calls for forwards or PPAs instead.

![Price-volume link](figures/price_volume_scatter.png)

**Basis risk** (`results/basis_risk.json`). Monthly anomaly correlation 0.90 and R² 0.81. The index put loses 14.7 % (April–September) and 16.6 % (pooled months) of the variance reduction achieved by a put on the plant's own output.

![Monthly output distributions](figures/monthly_output_distributions.png)
![Seasonal output profile](figures/seasonal_output_profile.png)

## Sensitivities (`results/sensitivity.json`)

- **Strike.**
  - 10th percentile: strip EUR 326 (burn) / EUR 426 (Monte Carlo); 24.2 % of seasonal variance removed at ratio 1, 33.2 % at `h*`.
  - 30th percentile: EUR 1,086 / EUR 1,172; 45.5 % and 51.8 %.
- **Block window ±30 days** (the first choice): strip EUR 797 and September EUR 193 by Monte Carlo.
- **Tick = median monthly capture price** instead of the output-weighted mean: strip EUR 386 (burn) / EUR 426 (Monte Carlo).
  - For each calendar month the percentage variance reduction does not depend on the tick, because revenue and payoff scale together.
  - Seasonal and pooled figures change slightly (34.4 % and 26.9 % at ratio 1), because the tick changes the relative weight of the months.
- **Index sites** (variance reduction at `h*`, monthly correlation with the plant):

| Index | Correlation | Variance reduction at `h*` |
|---|---|---|
| Nearest site (Parma) | 0.936 | 46.1 % |
| Three nearest sites | 0.912 | 46.3 % |
| Main six-site index | 0.899 | 43.1 % |
| Six sites plus Bologna | 0.926 | 45.8 % |

  Narrower or plant-including indices help by a few percentage points, at the cost of moral hazard or thinner indices.
- **Premium principle and loading.** These shift only the mean of hedged revenue. The full table is in `results/sensitivity.json`.

## Limitations

- **Satellite-modelled output.** PVGIS output is modelled from satellite data, not metered. Satellite gaps (about 60 days per site) are treated as missing. Basis risk against a real plant would be larger.
- **Short price sample.** Only 9 years of prices, dominated by the 2021–2023 crisis and above all 2022. The tick includes those prices, and lens (ii) results are qualitative.
- **Annual risk is understated** because simulated months are drawn independently. Monthly and April–September results are not affected.
- **September.** The simulated September index is wider than history, so the September Monte Carlo price is an upper estimate.
- **Index basis risk** remains (section above).
- **Not modelled:** transaction costs, credit risk and discounting.
- **Licence.** The licence of the wholesale price data is under review at the source (SMARD).

## How to reproduce

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-deps
make all     # downloads on first run (PVGIS: 7 calls; prices: 9 calls, about 5 minutes), then about 1 minute from cache
make lint
```

`make data` downloads and builds the datasets. `make analysis` fits the model, prices the contracts and runs the hedging and sensitivities. `make figures` draws the figures. `make test` runs the tests, including a check that every result number quoted in this README matches `results/`.

## Project structure

```
configs/        data.yaml (sources, sites), model.yaml (model, contract, hedge parameters)
src/solarhedge/ fetch, pvgis, prices, data, quality (data); volume, pipeline, validation, sites
                (volume model); contract, revenue, hedge (pricing and hedging); plotting
scripts/        one script per pipeline step (download, build, fit, price, hedge, sensitivity, figures)
tests/          unit tests and the README-numbers test
results/        JSON/CSV summaries (committed)
figures/        PNG figures (committed)
data/           raw and processed data (not committed)
```

## Related literature

- Benth, F. E., & Šaltytė Benth, J. (2012). *Modeling and Pricing in Financial Markets for Weather Derivatives*. World Scientific. https://doi.org/10.1142/8457
- Jewson, S., Brix, A., & Ziehmann, C. (2005). *Weather Derivative Valuation*. Cambridge University Press. https://doi.org/10.1017/CBO9780511493348
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*, 17(3), 1217–1241. https://doi.org/10.1214/aos/1176347265
- Hirth, L. (2013). The market value of variable renewables. *Energy Economics*, 38, 218–236. https://doi.org/10.1016/j.eneco.2013.02.004
- Romagnoli, S., & Sartini, B. (2026). A fuzzy-and-fair framework for solar irradiance modeling and derivative pricing: Bridging photovoltaic production risk and climate-linked finance. *Applied Energy*, 404, 127139. https://doi.org/10.1016/j.apenergy.2025.127139

How these relate to this project:
- The first two are monographs on weather-derivative modelling and valuation, the field this project works in.
- Künsch (1989) treats bootstrap resampling of blocks of dependent observations. The monthly block bootstrap here is a seasonal variant of that idea.
- Hirth (2013) studies the market value of variable renewables, the context of the capture-price analysis.
- Romagnoli and Sartini (2026) is related work on PV-output derivatives. This project uses standard methods (burn analysis, a seasonal time-series model and a block bootstrap), not their framework.

## Licence

The code is released under the MIT License (`LICENSE`). The data belong to their sources and are covered by the licences stated under Data.
