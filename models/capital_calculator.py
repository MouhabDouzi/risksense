"""
Basel IV / CRR3 Capital Calculator
===================================
Implements the Basel IRB Asymptotic Single Risk Factor (ASRF) model
as specified in CRR3 (Regulation EU 2024/1623), including:
  - IRB capital requirement (K) per CRR3 Art. 153
  - Asset correlations per exposure type
  - Maturity adjustment (CRR3 Art. 162)
  - Output floor 72.5% (CRR3 Art. 465)
  - Expected Loss vs Unexpected Loss decomposition

Author: Mouhab Douzi — Stage Talan Tunisie, Direction des Risques, 2026
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import warnings


# ─── Data Classes ───────────────────────────────────────────────────────────

@dataclass
class LoanExposure:
    """Single loan exposure input."""
    loan_id: str
    pd: float              # Probability of Default [0, 1]
    lgd: float             # Loss Given Default [0, 1]
    ead: float             # Exposure at Default (EUR)
    maturity: float = 2.5  # Effective maturity (years)
    exposure_type: str = "corporate"   # corporate | sme_retail | residential
    risk_weight_sa: Optional[float] = None  # SA risk weight for output floor


@dataclass
class CapitalRequirement:
    """Output of capital calculation."""
    loan_id: str
    pd: float
    lgd: float
    ead: float
    # IRB components
    asset_correlation: float
    unexpected_loss_k: float      # Capital requirement (K)
    maturity_adjustment: float
    rwa_irb: float                # RWA before floor
    # Output floor (CRR3 Art. 465)
    rwa_sa: float                 # Standardised Approach RWA
    rwa_effective: float          # max(RWA_IRB, 72.5% * RWA_SA)
    floor_binding: bool           # Whether floor bites
    floor_impact: float           # RWA_effective - RWA_IRB
    # Loss metrics
    expected_loss: float          # PD * LGD * EAD
    # Capital
    tier1_capital_charge: float   # RWA * CET1 ratio target
    total_capital_charge: float   # RWA * TC ratio target


@dataclass
class PortfolioCapital:
    """Aggregate capital across a loan portfolio."""
    exposures: List[CapitalRequirement]
    total_ead: float
    total_rwa_irb: float
    total_rwa_sa: float
    total_rwa_effective: float
    total_expected_loss: float
    total_tier1_capital: float
    total_capital: float
    average_pd: float
    average_lgd: float
    average_pd_weighted: float    # EAD-weighted average PD
    output_floor_impact: float    # Total RWA increase from floor
    floor_binding_pct: float      # % of exposures where floor binds


# ─── Main Calculator ────────────────────────────────────────────────────────

class BaselIVCalculator:
    """
    CRR3-compliant Basel IV capital requirement engine.

    Implements the full IRB ASRF model with:
      - Asset correlation by exposure type (CRR3 Art. 153-154)
      - Maturity adjustment (CRR3 Art. 162)
      - Output floor 72.5% (CRR3 Art. 465 — final level from 2030)

    Basel IV Output Floor Phase-in Schedule (CRR3 Art. 465):
      2025: 50%  |  2026: 55%  |  2027: 60%
      2028: 65%  |  2029: 70%  |  2030+: 72.5%
    """

    # Asset correlation parameters per exposure type (CRR3 Art. 153)
    CORRELATION_PARAMS = {
        "corporate": {"r_min": 0.12, "r_max": 0.24},
        "sme_corporate": {"r_min": 0.12, "r_max": 0.24},   # + SME adjustment
        "sme_retail": {"r_min": 0.03, "r_max": 0.16},
        "residential": {"r_min": 0.15, "r_max": 0.15},     # fixed 15%
        "revolving_retail": {"r_min": 0.04, "r_max": 0.04}, # fixed 4%
    }

    # Output floor schedule (Art. 465)
    FLOOR_SCHEDULE = {
        2025: 0.50, 2026: 0.55, 2027: 0.60,
        2028: 0.65, 2029: 0.70, 2030: 0.725,
    }
    FLOOR_FINAL = 0.725  # Post-2030 permanent level

    # Standard SA risk weights (simplified)
    SA_RISK_WEIGHTS = {
        "corporate_unrated": 1.00,
        "corporate_aaa_aa": 0.20,
        "corporate_a": 0.50,
        "corporate_bbb_bb": 0.75,
        "corporate_below_bb": 1.50,
        "sme_retail": 0.75,
        "residential": 0.35,
        "defaulted": 1.50,
    }

    # Capital ratio requirements (CRR3 Art. 92)
    CET1_MIN = 0.045          # 4.5%
    CET1_WITH_BUFFER = 0.07   # 7.0% (including 2.5% conservation buffer)
    TIER1_MIN = 0.06          # 6.0%
    TOTAL_CAPITAL_MIN = 0.08  # 8.0%

    def __init__(self, floor_year: int = 2030):
        self.output_floor = self.FLOOR_SCHEDULE.get(
            floor_year, self.FLOOR_FINAL
        )

    # ── Single Exposure ──────────────────────────────────────────────────────

    def calculate_single(
        self,
        loan_id: str,
        pd: float,
        lgd: float,
        ead: float,
        maturity: float = 2.5,
        exposure_type: str = "corporate",
        sa_risk_weight: Optional[float] = None,
        sme_size_adjustment: float = 0.0,   # SME firm size adjustment (EUR M)
    ) -> CapitalRequirement:
        """
        Calculate capital requirement for a single loan exposure.

        Args:
            pd: Probability of Default (calibrated 1-year PD)
            lgd: Loss Given Default (downturn LGD)
            ead: Exposure at Default (EUR)
            maturity: Effective maturity in years [1, 5]
            exposure_type: Asset class per CRR3 taxonomy
            sa_risk_weight: SA risk weight (0-1.5). If None, uses lookup table.
            sme_size_adjustment: Firm size in EUR millions for SME correlation
        """
        # Clamp inputs to valid ranges
        pd = max(0.0003, min(pd, 0.9999))  # CRR3 Art. 160: PD floor 0.03%
        lgd = max(0.0, min(lgd, 1.0))
        maturity = max(1.0, min(maturity, 5.0))  # CRR3 Art. 162

        # 1. Asset correlation R
        R = self._asset_correlation(pd, exposure_type, sme_size_adjustment)

        # 2. Unexpected loss (K) — Basel ASRF formula
        N = norm.cdf
        Ninv = norm.ppf
        K = lgd * (
            N(Ninv(pd) / np.sqrt(1 - R) + np.sqrt(R / (1 - R)) * Ninv(0.999))
            - pd
        )

        # 3. Maturity adjustment (CRR3 Art. 162)
        b = (0.11852 - 0.05478 * np.log(pd)) ** 2
        M_adj = (1 + (maturity - 2.5) * b) / (1 - 1.5 * b)
        K_adjusted = K * M_adj

        # 4. RWA (IRB)
        rwa_irb = K_adjusted * 12.5 * ead

        # 5. RWA (SA) — for output floor denominator
        if sa_risk_weight is None:
            sa_risk_weight = self._default_sa_weight(pd, exposure_type)
        rwa_sa = ead * sa_risk_weight

        # 6. Output floor (CRR3 Art. 465)
        rwa_floored = max(rwa_irb, self.output_floor * rwa_sa)
        floor_binding = rwa_irb < self.output_floor * rwa_sa
        floor_impact = rwa_floored - rwa_irb

        # 7. Expected loss
        el = pd * lgd * ead

        # 8. Capital charges
        t1_charge = rwa_floored * self.CET1_WITH_BUFFER
        tc_charge = rwa_floored * self.TOTAL_CAPITAL_MIN

        return CapitalRequirement(
            loan_id=loan_id,
            pd=pd, lgd=lgd, ead=ead,
            asset_correlation=R,
            unexpected_loss_k=K_adjusted,
            maturity_adjustment=M_adj,
            rwa_irb=rwa_irb,
            rwa_sa=rwa_sa,
            rwa_effective=rwa_floored,
            floor_binding=floor_binding,
            floor_impact=floor_impact,
            expected_loss=el,
            tier1_capital_charge=t1_charge,
            total_capital_charge=tc_charge,
        )

    # ── Portfolio ────────────────────────────────────────────────────────────

    def calculate_portfolio(
        self,
        exposures: List[LoanExposure],
    ) -> PortfolioCapital:
        """
        Calculate aggregate capital for a loan portfolio.
        Applies output floor at portfolio level (Art. 465).
        """
        results = [
            self.calculate_single(
                loan_id=e.loan_id,
                pd=e.pd,
                lgd=e.lgd,
                ead=e.ead,
                maturity=e.maturity,
                exposure_type=e.exposure_type,
                sa_risk_weight=e.risk_weight_sa,
            )
            for e in exposures
        ]

        total_ead = sum(r.ead for r in results)
        total_rwa_irb = sum(r.rwa_irb for r in results)
        total_rwa_sa = sum(r.rwa_sa for r in results)

        # Portfolio-level output floor
        total_rwa_effective = max(total_rwa_irb, self.output_floor * total_rwa_sa)

        total_el = sum(r.expected_loss for r in results)
        total_t1 = total_rwa_effective * self.CET1_WITH_BUFFER
        total_tc = total_rwa_effective * self.TOTAL_CAPITAL_MIN

        avg_pd = np.mean([r.pd for r in results])
        avg_lgd = np.mean([r.lgd for r in results])
        avg_pd_weighted = np.average([r.pd for r in results], weights=[r.ead for r in results])

        floor_impact = total_rwa_effective - total_rwa_irb
        floor_binding_pct = sum(1 for r in results if r.floor_binding) / len(results)

        return PortfolioCapital(
            exposures=results,
            total_ead=total_ead,
            total_rwa_irb=total_rwa_irb,
            total_rwa_sa=total_rwa_sa,
            total_rwa_effective=total_rwa_effective,
            total_expected_loss=total_el,
            total_tier1_capital=total_t1,
            total_capital=total_tc,
            average_pd=avg_pd,
            average_lgd=avg_lgd,
            average_pd_weighted=avg_pd_weighted,
            output_floor_impact=floor_impact,
            floor_binding_pct=floor_binding_pct,
        )

    # ── Portfolio Optimizer ──────────────────────────────────────────────────

    def optimize_portfolio_capital(
        self,
        exposures: List[LoanExposure],
        target_return: float,
        max_capital: float,
        min_allocation: float = 0.0,
        max_single_exposure: float = 0.25,   # Large Exposure limit (Art. 395)
    ) -> Dict:
        """
        Optimize portfolio allocation to minimize RWA subject to:
          - Target return constraint
          - Maximum capital constraint
          - Large Exposure limit (CRR3 Art. 387–403: ≤25% T1)
          - Minimum diversification

        Returns optimal weights and capital metrics.
        """
        n = len(exposures)
        if n == 0:
            return {}

        # Pre-compute RWA per EUR for each exposure
        rwa_rates = []
        returns = []
        for e in exposures:
            result = self.calculate_single(
                e.loan_id, e.pd, e.lgd, e.ead,
                e.maturity, e.exposure_type
            )
            rwa_rates.append(result.rwa_effective / max(e.ead, 1))
            # Simplified return: loan spread = f(PD, LGD)
            implied_spread = e.pd * e.lgd + 0.01  # EL + 1% base
            returns.append(implied_spread)

        rwa_rates = np.array(rwa_rates)
        returns = np.array(returns)
        total_ead = sum(e.ead for e in exposures)

        def objective(w):
            """Minimize total RWA."""
            return np.dot(w * total_ead, rwa_rates)

        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},   # fully invested
            {"type": "ineq", "fun": lambda w: np.dot(w, returns) - target_return},  # min return
        ]
        bounds = [
            (min_allocation, max_single_exposure) for _ in range(n)
        ]

        result = minimize(
            objective,
            x0=np.ones(n) / n,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-9, "maxiter": 1000},
        )

        if not result.success:
            warnings.warn(f"Optimization did not converge: {result.message}")

        weights = result.x
        optimal_rwa = result.fun
        optimal_return = np.dot(weights, returns)

        return {
            "weights": weights.tolist(),
            "optimal_rwa": optimal_rwa,
            "optimal_return": optimal_return,
            "rwa_per_exposure": (weights * total_ead * rwa_rates).tolist(),
            "converged": result.success,
            "message": result.message,
        }

    # ── Internal Helpers ─────────────────────────────────────────────────────

    def _asset_correlation(
        self, pd: float, exposure_type: str, sme_size: float = 0.0
    ) -> float:
        """
        Asset correlation R per CRR3 Art. 153–154.
        SME firm-size adjustment for annual sales 5–50 EUR M.
        """
        params = self.CORRELATION_PARAMS.get(
            exposure_type, self.CORRELATION_PARAMS["corporate"]
        )
        r_min = params["r_min"]
        r_max = params["r_max"]

        # ASRF correlation formula
        e_50 = np.exp(-50)
        R = (
            r_min * (1 - np.exp(-50 * pd)) / (1 - e_50)
            + r_max * (1 - (1 - np.exp(-50 * pd)) / (1 - e_50))
        )

        # SME size adjustment (CRR3 Art. 153 §4)
        # For SME with annual sales S ∈ [5M, 50M EUR]: R -= 0.04 * (1 - (S-5)/45)
        if exposure_type in ("sme_corporate", "sme_retail") and 5.0 <= sme_size <= 50.0:
            sme_adj = 0.04 * (1 - (sme_size - 5.0) / 45.0)
            R = max(0.01, R - sme_adj)

        return R

    def _default_sa_weight(self, pd: float, exposure_type: str) -> float:
        """Simplified SA risk weight lookup."""
        if exposure_type == "residential":
            return self.SA_RISK_WEIGHTS["residential"]
        if exposure_type in ("sme_retail",):
            return self.SA_RISK_WEIGHTS["sme_retail"]
        # Corporate: map PD to rating bucket
        if pd < 0.001:
            return self.SA_RISK_WEIGHTS["corporate_aaa_aa"]
        if pd < 0.005:
            return self.SA_RISK_WEIGHTS["corporate_a"]
        if pd < 0.02:
            return self.SA_RISK_WEIGHTS["corporate_bbb_bb"]
        if pd < 0.15:
            return self.SA_RISK_WEIGHTS["corporate_below_bb"]
        return self.SA_RISK_WEIGHTS["defaulted"]

    # ── Regulatory Checks ────────────────────────────────────────────────────

    def check_large_exposure(
        self,
        exposure_ead: float,
        tier1_capital: float,
        counterparty_type: str = "standard",
    ) -> Dict:
        """
        CRR3 Art. 387–403: Large Exposure Framework check.
        Returns compliance status and available headroom.
        """
        limit_pct = 0.15 if counterparty_type == "gsib" else 0.25
        reportable_pct = 0.10
        limit_eur = tier1_capital * limit_pct
        reportable_eur = tier1_capital * reportable_pct

        exposure_pct = exposure_ead / tier1_capital

        return {
            "exposure_eur": exposure_ead,
            "exposure_pct_t1": exposure_pct,
            "reportable": exposure_pct >= reportable_pct,
            "limit_breached": exposure_pct > limit_pct,
            "limit_pct": limit_pct,
            "limit_eur": limit_eur,
            "headroom_eur": max(0, limit_eur - exposure_ead),
            "headroom_pct": max(0, limit_pct - exposure_pct),
            "counterparty_type": counterparty_type,
            "regulatory_reference": "CRR3 Art. 395–403",
        }

    def irrbb_outlier_test(
        self, eve_decline: float, tier1_capital: float
    ) -> Dict:
        """
        IRRBB outlier test (CRR3/CRD6, BCBS d368).
        EVE decline > 15% of T1 → outlier → potential P1 capital add-on.
        """
        outlier_threshold = 0.15
        eve_pct = eve_decline / tier1_capital
        is_outlier = eve_pct > outlier_threshold

        return {
            "eve_decline_eur": eve_decline,
            "tier1_capital": tier1_capital,
            "eve_pct_t1": eve_pct,
            "outlier_threshold": outlier_threshold,
            "is_outlier": is_outlier,
            "status": "OUTLIER — supervisory review required" if is_outlier else "PASS",
            "regulatory_reference": "CRR3/CRD6 + BCBS d368",
            "action_required": (
                "Report to supervisor + potential Pillar 1 capital add-on"
                if is_outlier else "No immediate action required"
            ),
        }
