"""Unit tests for Basel IV Capital Calculator."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from risksense.models.capital_calculator import BaselIVCalculator, LoanExposure


@pytest.fixture
def calc():
    return BaselIVCalculator(floor_year=2030)


def test_basic_irb(calc):
    r = calc.calculate_single("T1", 0.025, 0.45, 1_000_000)
    assert r.rwa_irb > 0
    assert r.unexpected_loss_k > 0
    assert 0 < r.asset_correlation < 1


def test_output_floor_applied(calc):
    """Floor must make RWA_effective >= 72.5% of RWA_SA."""
    r = calc.calculate_single("T2", 0.001, 0.10, 1_000_000, sa_risk_weight=1.0)
    assert r.rwa_effective >= calc.output_floor * r.rwa_sa - 0.01


def test_pd_floor(calc):
    """CRR3 Art. 160: PD minimum 0.03%."""
    r = calc.calculate_single("T3", 0.0001, 0.45, 1_000_000)
    assert r.pd >= 0.0003


def test_large_exposure_gsib(calc):
    le = calc.check_large_exposure(3_000_000, 15_000_000, "gsib")
    assert le["limit_pct"] == 0.15
    assert le["reportable"] is True


def test_large_exposure_standard(calc):
    le = calc.check_large_exposure(1_000_000, 15_000_000, "standard")
    assert le["limit_pct"] == 0.25
    assert le["limit_breached"] is False


def test_irrbb_outlier(calc):
    result = calc.irrbb_outlier_test(eve_decline=2_000_000, tier1_capital=10_000_000)
    assert result["is_outlier"] is True  # 20% > 15% threshold


def test_irrbb_pass(calc):
    result = calc.irrbb_outlier_test(eve_decline=1_000_000, tier1_capital=10_000_000)
    assert result["is_outlier"] is False  # 10% < 15%


def test_portfolio(calc):
    exposures = [
        LoanExposure(f"L{i}", 0.02 + i*0.005, 0.45, 500_000)
        for i in range(10)
    ]
    p = calc.calculate_portfolio(exposures)
    assert p.total_ead == pytest.approx(5_000_000)
    assert p.total_rwa_effective > 0
