import numpy as np
import pytest

from srt_model.monte_carlo_risk import (
    MonteCarloConfig,
    simulate_portfolio_losses,
    analyze_tranche_risk,
    tranche_loss_distribution,
)
from srt_model.cashflow_waterfall import Tranche


def test_simulation_is_reproducible_with_same_seed(small_portfolio):
    cfg = MonteCarloConfig(n_paths=500, seed=123)
    result1 = simulate_portfolio_losses(small_portfolio, cfg)
    result2 = simulate_portfolio_losses(small_portfolio, cfg)
    assert np.array_equal(result1["portfolio_losses"], result2["portfolio_losses"])
    assert np.array_equal(result1["default_counts"], result2["default_counts"])


def test_losses_are_bounded_by_total_balance(small_portfolio):
    result = simulate_portfolio_losses(small_portfolio, MonteCarloConfig(n_paths=500, seed=7))
    assert (result["portfolio_losses"] >= 0).all()
    assert (result["portfolio_losses"] <= result["total_balance"] + 1e-6).all()


def test_higher_correlation_increases_tail_risk_for_similar_expected_loss(small_portfolio):
    low_rho = simulate_portfolio_losses(small_portfolio, MonteCarloConfig(n_paths=4000, rho=0.01, seed=42))
    high_rho = simulate_portfolio_losses(small_portfolio, MonteCarloConfig(n_paths=4000, rho=0.5, seed=42))
    # Correlation should not move the mean much but should fatten the tail.
    low_var99 = np.percentile(low_rho["portfolio_losses"], 99)
    high_var99 = np.percentile(high_rho["portfolio_losses"], 99)
    assert high_var99 > low_var99


def test_convergence_more_paths_reduces_standard_error(small_portfolio):
    cfg_small = MonteCarloConfig(n_paths=300, seed=5)
    cfg_large = MonteCarloConfig(n_paths=6000, seed=5)
    small_result = simulate_portfolio_losses(small_portfolio, cfg_small)
    large_result = simulate_portfolio_losses(small_portfolio, cfg_large)
    se_small = small_result["portfolio_losses"].std(ddof=1) / np.sqrt(cfg_small.n_paths)
    se_large = large_result["portfolio_losses"].std(ddof=1) / np.sqrt(cfg_large.n_paths)
    assert se_large < se_small


def test_tail_metrics_ordering(small_portfolio):
    results = analyze_tranche_risk(small_portfolio, config=MonteCarloConfig(n_paths=3000, seed=9))
    pm = results["portfolio_loss_metrics"]
    assert pm["var_99"] >= pm["var_95"]
    assert pm["expected_shortfall_99"] >= pm["var_99"] - 1e-6
    assert pm["expected_shortfall_95"] >= pm["var_95"] - 1e-6
    assert pm["expected_loss"] <= pm["var_95"] + 1e-6


def test_tranche_loss_distribution_respects_attachment_detachment():
    tranche = Tranche("Mezzanine", attachment_pct=0.04, detachment_pct=0.12, coupon_annual=0.10)
    pool_balance = 1_000_000_000.0
    portfolio_losses = np.array([0.0, 30_000_000.0, 60_000_000.0, 200_000_000.0])
    tranche_losses = tranche_loss_distribution(portfolio_losses, pool_balance, tranche)
    expected = np.array([0.0, 0.0, 20_000_000.0, 80_000_000.0])
    assert np.allclose(tranche_losses, expected)


def test_junior_tranches_have_higher_expected_loss_than_senior(small_portfolio):
    results = analyze_tranche_risk(small_portfolio, config=MonteCarloConfig(n_paths=3000, seed=13))
    senior_el = results["tranche_loss_metrics"]["Senior"]["expected_loss_pct"]
    mezz_el = results["tranche_loss_metrics"]["Mezzanine"]["expected_loss_pct"]
    first_loss_el = results["tranche_loss_metrics"]["First-Loss"]["expected_loss_pct"]
    assert first_loss_el >= mezz_el >= senior_el


# --- run-off pool ------------------------------------------------------------


def _loans(n, balance=1.0, pd_1yr=0.03, lgd=0.5, term=36, seasoning=0, kind="Bullet", coupon=0.08):
    import pandas as pd

    return pd.DataFrame({
        "current_balance": [balance] * n, "pd_1yr": [pd_1yr] * n, "lgd": [lgd] * n, "term_months": [term] * n,
        "seasoning_months": [seasoning] * n, "amortization_type": [kind] * n, "interest_rate": [coupon] * n,
    })


def test_balance_factor_matches_a_level_payment_schedule():
    from srt_model.finance_utils import level_payment_amortization
    from srt_model.monte_carlo_risk import balance_factor

    pay, bal = level_payment_amortization(100.0, 0.09, 24), 100.0
    for _ in range(10):
        bal -= pay - bal * 0.09 / 12
    got = balance_factor(np.array(10.0), np.array(24.0), np.array(0.09), np.array(True), 0.0)
    assert float(got) == pytest.approx(bal / 100.0, abs=1e-9)
    assert float(balance_factor(np.array(24.0), np.array(24.0), np.array(0.09), np.array(False), 0.0)) == 0.0


def test_bullet_loans_default_only_before_maturity():
    cfg = MonteCarloConfig(n_paths=4000, rho=0.0, run_off=True, horizon_years=5.0, annual_cpr=0.0, seed=1)
    out = simulate_portfolio_losses(_loans(400), cfg)
    expected = 1 - (1 - 0.03) ** 3  # three year loans, even though the horizon is five
    assert out["default_counts"].mean() / 400 == pytest.approx(expected, rel=0.02)
    assert out["portfolio_losses"].mean() / 400 == pytest.approx(expected * 0.5, rel=0.02)


def test_run_off_equals_static_when_nothing_matures_or_pays_down():
    loans = _loans(300, term=600)
    a = simulate_portfolio_losses(loans, MonteCarloConfig(n_paths=500, seed=3))
    b = simulate_portfolio_losses(loans, MonteCarloConfig(n_paths=500, seed=3, run_off=True, annual_cpr=0.0))
    np.testing.assert_allclose(a["portfolio_losses"], b["portfolio_losses"])


def test_run_off_never_loses_more_than_static_on_any_path():
    loans = _loans(300, kind="Amortizing", term=48)
    a = simulate_portfolio_losses(loans, MonteCarloConfig(n_paths=500, seed=4))
    b = simulate_portfolio_losses(loans, MonteCarloConfig(n_paths=500, seed=4, run_off=True))
    assert (b["portfolio_losses"] <= a["portfolio_losses"] + 1e-9).all()


def test_mezzanine_loss_on_the_default_pool_matches_the_readme():
    from srt_model.loan_portfolio import generate_synthetic_portfolio

    r = analyze_tranche_risk(generate_synthetic_portfolio(), config=MonteCarloConfig(run_off=True, horizon_years=7.0))
    assert r["tranche_loss_metrics"]["Mezzanine"]["expected_loss_pct"] == pytest.approx(0.12, abs=0.01)
