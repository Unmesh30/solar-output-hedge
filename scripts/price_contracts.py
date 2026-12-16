"""M2-M3: monthly puts on the regional index and the April-September strip.

Prices each contract by burn analysis (average historical payoff, 2005-2023) and
Monte Carlo (main block-bootstrap model; AR model as comparison), at the 10th,
20th and 30th percentile strikes. Writes ``results/premiums.json`` and the main
strike's table ``results/premiums.csv``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from solarhedge import contract
from solarhedge.config import PROCESSED_DIR, RESULTS_DIR, load_config

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def main() -> None:
    cfg = load_config("model.yaml")
    con, prem = cfg["contract"], cfg["premium"]
    sim = np.load(PROCESSED_DIR / "sim_main.npz")
    hist_index = pd.DataFrame(sim["hist_index"], index=sim["years"], columns=range(1, 13))
    tick = np.array(
        json.loads((RESULTS_DIR / "revenue.json").read_text())["tick_eur_per_kwh_by_month"]
    )
    size, strip = con["size_kwp"], con["strip_months"]
    cols = [m - 1 for m in strip]

    out = {
        "size_kwp": size,
        "tick_eur_per_kwh": tick.tolist(),
        "strip_months": strip,
        "n_hist_years": int(len(hist_index)),
        "n_paths": int(sim["index"].shape[0]),
        "by_strike": {},
    }
    for q in con["strike_quantiles"]:
        k = contract.strikes(hist_index, q)
        burn = contract.put_payoff(hist_index.to_numpy(), k, tick, size)
        mc = contract.put_payoff(sim["index"], k, tick, size)
        mc_ar = contract.put_payoff(sim["index_ar"], k, tick, size)
        table = contract.price_table(burn, mc, mc_ar, strip, prem["loadings"], prem["sd_lambdas"])
        for row in table["monthly"]:
            b, m_ = row["burn"], row["mc"]
            # Distance of the Monte Carlo price from burn analysis in units of the
            # burn estimate's standard error (19 observations).
            row["mc_minus_burn_in_burn_se"] = (
                (m_["expected_payoff"] - b["expected_payoff"]) / b["se"] if b["se"] > 0 else None
            )
            row["ar_to_mc_ratio"] = (
                row["mc_ar"]["expected_payoff"] / m_["expected_payoff"]
                if m_["expected_payoff"] > 0
                else None
            )
        s = table["strip"]
        s["mc_minus_burn_in_burn_se"] = (
            s["mc"]["expected_payoff"] - s["burn"]["expected_payoff"]
        ) / s["burn"]["se"]
        s["ar_to_mc_ratio"] = s["mc_ar"]["expected_payoff"] / s["mc"]["expected_payoff"]
        annual = {
            name: float(p.sum(axis=1).mean())
            for name, p in (("burn", burn), ("mc", mc), ("mc_ar", mc_ar))
        }
        out["by_strike"][str(q)] = {
            "strike_kwh_per_kwp": k.tolist(),
            "monthly": table["monthly"],
            "strip": s,
            "all_twelve_months_expected_payoff": annual,
            "ar_to_mc_ratio_all_months": annual["mc_ar"] / annual["mc"],
            "historical_strip_payoffs_by_year": dict(
                zip(
                    map(str, hist_index.index),
                    burn[:, cols].sum(axis=1).round(0).tolist(),
                    strict=True,
                )
            ),
        }

    main_q = str(con["strike_quantile"])
    main = out["by_strike"][main_q]
    rows = []
    for m, row in enumerate(main["monthly"]):
        rows.append(
            {
                "month": MONTHS[m],
                "strike_kwh_per_kwp": main["strike_kwh_per_kwp"][m],
                "tick_eur_per_mwh": tick[m] * 1000.0,
                "burn_expected_eur": row["burn"]["expected_payoff"],
                "burn_se_eur": row["burn"]["se"],
                "mc_expected_eur": row["mc"]["expected_payoff"],
                "mc_se_eur": row["mc"]["se"],
                "mc_ar_expected_eur": row["mc_ar"]["expected_payoff"],
                "mc_premium_10pct_eur": row["mc"]["premiums"]["ev_loading_0.1"],
                "mc_premium_20pct_eur": row["mc"]["premiums"]["ev_loading_0.2"],
                "mc_premium_sd_0.2_eur": row["mc"]["premiums"]["sd_lambda_0.2"],
                "burn_premium_10pct_eur": row["burn"]["premiums"]["ev_loading_0.1"],
            }
        )
    s = main["strip"]
    rows.append(
        {
            "month": "Apr-Sep strip",
            "strike_kwh_per_kwp": np.nan,
            "tick_eur_per_mwh": np.nan,
            "burn_expected_eur": s["burn"]["expected_payoff"],
            "burn_se_eur": s["burn"]["se"],
            "mc_expected_eur": s["mc"]["expected_payoff"],
            "mc_se_eur": s["mc"]["se"],
            "mc_ar_expected_eur": s["mc_ar"]["expected_payoff"],
            "mc_premium_10pct_eur": s["mc"]["premiums"]["ev_loading_0.1"],
            "mc_premium_20pct_eur": s["mc"]["premiums"]["ev_loading_0.2"],
            "mc_premium_sd_0.2_eur": s["mc"]["premiums"]["sd_lambda_0.2"],
            "burn_premium_10pct_eur": s["burn"]["premiums"]["ev_loading_0.1"],
        }
    )
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).round(2).to_csv(RESULTS_DIR / "premiums.csv", index=False)
    (RESULTS_DIR / "premiums.json").write_text(json.dumps(out, indent=2) + "\n")
    print(pd.DataFrame(rows).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
