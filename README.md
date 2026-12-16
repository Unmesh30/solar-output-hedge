# solar-output-hedge

Pricing a monthly put on a regional PV-output index to hedge the revenue of a
1 MWp solar plant near Bologna that sells at the Italian North-zone day-ahead price.

Status: data pipeline complete (Phases 0–2). Model, pricing, hedging results and
the full write-up follow in later phases.

## Data

| Source | Use | Licence and attribution |
|---|---|---|
| PVGIS v5.3 `seriescalc` (European Commission, Joint Research Centre), radiation database PVGIS-SARAH3, 2005–2023 | Hourly output of a 1 kWp system at the plant site and six other Po Valley sites | "The information provided by PVGIS is free and there are no restrictions on its use." Attribution: Data and calculations based on PVGIS – © European Union, Joint Research Centre |
| Energy-Charts API `/v2/price`, `bzn=IT-North` (Fraunhofer ISE) | Hourly day-ahead price, 2015-01-05 to 2023-12-31 | CC BY 4.0, from Bundesnetzagentur \| SMARD.de (licence stated in every API response). Source: Energy-Charts.info |

Raw downloads are cached under `data/raw/` and are not part of the repository;
only code and small derived summaries are committed.

## How to reproduce

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-deps
make data    # first run downloads about 5 minutes of throttled price requests
make test lint
```
