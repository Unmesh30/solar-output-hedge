"""Phase 1 feasibility probe: one PVGIS call (Bologna) and one Energy-Charts call.

Writes coverage, fields, units, resolution and licence strings to
``results/phase1_feasibility.json``. Both responses are cached, so a re-run makes
no network requests.
"""

from __future__ import annotations

import json

from solarhedge import prices, pvgis
from solarhedge.config import RAW_DIR, RESULTS_DIR, load_config
from solarhedge.data import site_response
from solarhedge.fetch import get_json

PROBE_MONTH = ("2015-06-01", "2015-06-30")


def main() -> None:
    cfg = load_config()

    pv_raw = site_response(cfg["plant"], cfg)
    pv = pvgis.parse_hourly(pv_raw)
    hourly_meta = pv_raw["meta"]["outputs"]["hourly"]

    ec = cfg["energy_charts"]
    params = prices.price_params(ec["bzn"], *PROBE_MONTH)
    pr_raw, _, _ = get_json(ec["url"], params, RAW_DIR / "energy_charts", ec["min_interval_s"])
    pr = prices.parse_prices(pr_raw)
    step = pr.index.to_series().diff().dropna()

    out = {
        "pvgis": {
            "site": cfg["plant"],
            "inputs": pv_raw["inputs"],
            "timestamp": hourly_meta["timestamp"],
            "fields": {k: v.get("units") for k, v in hourly_meta["variables"].items()},
            "first_utc": str(pv.index.min()),
            "last_utc": str(pv.index.max()),
            "n_hours": len(pv),
            "annual_kwh_per_kwp": {
                str(y): round(v, 1)
                for y, v in pv["kwh_per_kwp"].groupby(pv.index.year).sum().items()
            },
        },
        "energy_charts": {
            "request": params,
            "bidding_zone": pr_raw["bidding_zone"],
            "unit": pr_raw["unit"],
            "timezone": pr_raw["timezone"],
            "resolution": pr_raw["resolution"],
            "available_from": pr_raw["available_from"],
            "available_until": pr_raw["available_until"],
            "n_values": int(pr.notna().sum()),
            "n_missing": int(pr.isna().sum()),
            "step_counts_utc": {str(k): int(v) for k, v in step.value_counts().items()},
            "license": pr_raw["license"],
        },
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "phase1_feasibility.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["energy_charts"], indent=2))


if __name__ == "__main__":
    main()
