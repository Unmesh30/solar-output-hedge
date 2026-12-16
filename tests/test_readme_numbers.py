"""Every result number quoted in README.md must equal its value in results/.

``readme_values`` lists each quoted number with the file and key it comes from and
the exact text used in the README; the test checks that each text appears.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def eur(x: float) -> str:
    return f"EUR {x:,.0f}"


def readme_values() -> dict[str, str]:
    """Name -> text as it appears in README.md, computed from results/."""
    v, m = load("volume_validation"), load("volume_model")
    p, r = load("premiums"), load("revenue")
    h, b, s, w = (
        load("hedge_effectiveness"),
        load("basis_risk"),
        load("sensitivity"),
        load("window_selection"),
    )
    st = p["by_strike"]["0.2"]
    vo = h["lenses"]["volume_only"]["simulation"]
    ap = h["lenses"]["actual_prices"]["simulation"]
    bb, ar = v["block_bootstrap"], v["ar_comparison"]
    sep = st["monthly"][8]
    win = s["block_window"]["windows"]
    tick = s["tick"]
    corr = r["correlation_volume_anomaly_vs"]
    vals = {
        # Premiums (20th-percentile strike, April-September strip, 1 MWp).
        "strip_burn": eur(st["strip"]["burn"]["expected_payoff"]),
        "strip_burn_se": eur(st["strip"]["burn"]["se"]),
        "strip_mc": eur(st["strip"]["mc"]["expected_payoff"]),
        "strip_ar": eur(st["strip"]["mc_ar"]["expected_payoff"]),
        "strip_mc_premium_10": eur(st["strip"]["mc"]["premiums"]["ev_loading_0.1"]),
        "strip_mc_minus_burn_se": f"{st['strip']['mc_minus_burn_in_burn_se']:.2f} burn SE",
        "ar_ratio_strip": f"{st['strip']['ar_to_mc_ratio']:.2f}",
        "ar_ratio_all": f"{st['ar_to_mc_ratio_all_months']:.2f}",
        "all12_mc": eur(st["all_twelve_months_expected_payoff"]["mc"]),
        "all12_burn": eur(st["all_twelve_months_expected_payoff"]["burn"]),
        "sep_burn": eur(sep["burn"]["expected_payoff"]),
        "sep_mc": eur(sep["mc"]["expected_payoff"]),
        "sep_mc_minus_burn_se": f"{sep['mc_minus_burn_in_burn_se']:.1f} burn SE",
        # Volume model validation.
        "median_sd_plant": f"{bb['plant']['median_sd_ratio']:.2f}",
        "median_sd_index": f"{bb['index']['median_sd_ratio']:.2f}",
        "aprsep_sd_plant": f"{bb['plant']['apr_sep']['sd_ratio_sim_to_hist']:.2f}",
        "aprsep_sd_index": f"{bb['index']['apr_sep']['sd_ratio_sim_to_hist']:.2f}",
        "annual_sd_plant": f"{bb['plant']['annual']['sd_ratio_sim_to_hist']:.2f}",
        "annual_sd_index": f"{bb['index']['annual']['sd_ratio_sim_to_hist']:.2f}",
        "ar_median_sd_plant": f"{ar['plant']['median_sd_ratio']:.2f}",
        "ar_median_sd_index": f"{ar['index']['median_sd_ratio']:.2f}",
        "ar_nov_p": f"p = {ar['plant']['months'][10]['ks_p']:.3f}",
        "z_anova_plant": f"p = {m['plant']['z_by_month']['anova_p']:.2f}",
        "z_anova_index": f"p = {m['index']['z_by_month']['anova_p']:.2f}",
        "ar_phi_plant": f"{m['plant']['ar_comparison']['coef'][0]:.2f}",
        "ar_phi_index": f"{m['index']['ar_comparison']['coef'][0]:.2f}",
        "sep_ratio_pm30": f"{w['windows']['pm30']['september_sd_ratio_index']:.2f}",
        "sep_ratio_pm15": f"{w['windows']['pm15']['september_sd_ratio_index']:.2f}",
        "sep_ratio_season30": f"{w['windows']['pm30_season']['september_sd_ratio_index']:.2f}",
        "sep_ratio_season15": f"{w['windows']['pm15_season']['september_sd_ratio_index']:.2f}",
        "min_blocks": f"{m['eligible_blocks_per_month'] and min(m['eligible_blocks_per_month'])}",
        # Hedge effectiveness, lens (i), April-September, simulation.
        "vo_unhedged_sd": eur(vo["apr_sep"]["unhedged"]["sd"]),
        "vo_hedged_sd": eur(vo["apr_sep"]["ratio_1"]["sd"]),
        "vo_vr1": pct(vo["apr_sep"]["ratio_1"]["variance_reduction"]),
        "vo_vropt": pct(vo["apr_sep"]["ratio_opt"]["variance_reduction"]),
        "vo_hopt": f"{vo['apr_sep']['opt_ratio']:.2f}",
        "vo_unhedged_cvar": eur(vo["apr_sep"]["unhedged"]["cvar_level"]),
        "vo_hedged_cvar": eur(vo["apr_sep"]["ratio_1"]["cvar_level"]),
        "vo_unhedged_var": eur(vo["apr_sep"]["unhedged"]["var_level"]),
        "vo_hedged_var": eur(vo["apr_sep"]["ratio_1"]["var_level"]),
        "vo_unhedged_mean": eur(vo["apr_sep"]["unhedged"]["mean"]),
        "vo_hedged_mean": eur(vo["apr_sep"]["ratio_1"]["mean"]),
        "vo_pooled_vr1": pct(vo["monthly_pooled"]["variance_reduction_ratio_1"]),
        "vo_pooled_vropt": pct(vo["monthly_pooled"]["variance_reduction_ratio_opt"]),
        "vo_pooled_hopt": f"{vo['monthly_pooled']['opt_ratio']:.2f}",
        # Lens (ii).
        "ap_unhedged_sd": eur(ap["apr_sep"]["unhedged"]["sd"]),
        "ap_pooled_vr1": pct(ap["monthly_pooled"]["variance_reduction_ratio_1"]),
        "ap_aprsep_vr1": pct(ap["apr_sep"]["ratio_1"]["variance_reduction"]),
        # Revenue and the price-volume link.
        "capture_ratio": f"{r['overall_capture_ratio']:.3f}",
        "corr_capture": f"{corr['capture_price']['pearson']:.2f}",
        "corr_ratio": f"{corr['capture_ratio']['pearson']:.2f}",
        "corr_ratio_p": f"p = {corr['capture_ratio']['pearson_p']:.3f}",
        "capture_r2": f"{r['capture_model']['r2']:.3f}",
        "revenue_2020": eur(r["annual"]["2020"]["revenue_eur"]),
        "revenue_2022": eur(r["annual"]["2022"]["revenue_eur"]),
        # Basis risk.
        "basis_corr": f"{b['monthly_anomaly_correlation_hist_pooled']:.2f}",
        "basis_r2": f"{b['regression_plant_on_index_monthly_anomaly']['r2']:.2f}",
        "basis_lost_aprsep": pct(
            b["volume_lens_effect"]["simulation"][
                "share_of_own_put_effect_lost_to_basis_apr_sep_opt"
            ]
        ),
        "basis_lost_monthly": pct(
            b["volume_lens_effect"]["simulation"][
                "share_of_own_put_effect_lost_to_basis_monthly_opt"
            ]
        ),
        # Sensitivities.
        "pm30_strip_mc": eur(win["pm30"]["strip_mc_expected"]),
        "pm30_sep_mc": eur(win["pm30"]["september_mc_expected"]),
        "median_tick_strip_mc": eur(tick["median_capture"]["strip_mc_expected"]),
        "median_tick_strip_burn": eur(tick["median_capture"]["strip_burn_expected"]),
        "median_tick_vr1": pct(
            tick["median_capture"]["volume_only"]["apr_sep_variance_reduction_ratio_1"]
        ),
        "median_tick_pooled_vr1": pct(
            tick["median_capture"]["volume_only"]["monthly_pooled_variance_reduction_ratio_1"]
        ),
    }
    for q in ("0.1", "0.3"):
        x = s["strike"][q]
        vals[f"strike_{q}_burn"] = eur(x["strip_burn_expected"])
        vals[f"strike_{q}_mc"] = eur(x["strip_mc_expected"])
        vals[f"strike_{q}_vr1"] = pct(x["volume_only"]["apr_sep_variance_reduction_ratio_1"])
        vals[f"strike_{q}_vropt"] = pct(x["volume_only"]["apr_sep_variance_reduction_opt"])
    for name, x in s["index_sites"]["variants"].items():
        vals[f"sites_{name}_corr"] = f"{x['monthly_anomaly_correlation_with_plant']:.3f}"
        vals[f"sites_{name}_vropt"] = pct(x["volume_only"]["apr_sep_variance_reduction_opt"])
    return vals


README = (ROOT / "README.md").read_text()


@pytest.mark.parametrize("name,text", sorted(readme_values().items()))
def test_number_appears_in_readme(name, text):
    assert text in README, f"{name}: '{text}' not found in README.md"


def test_monthly_variance_reduction_does_not_depend_on_tick():
    tick = load("sensitivity")["tick"]
    a = tick["mean_capture_main"]["volume_only_monthly_variance_reduction_ratio_1"]
    b = tick["median_capture"]["volume_only_monthly_variance_reduction_ratio_1"]
    assert a == pytest.approx(b, abs=1e-12)


def test_readme_has_no_unlisted_eur_amounts():
    listed = set(readme_values().values())
    for amount in re.findall(r"EUR \d{1,3}(?:,\d{3})*", README):
        assert amount in listed, f"README amount {amount} is not traced to results/"
