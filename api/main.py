"""
RiskSense API — FastAPI Application
=====================================
REST API for AI-powered credit scoring and Basel IV capital calculation.
Deployable on-premise or cloud (Docker / Kubernetes).

Endpoints:
  POST /api/v1/credit/score        — Score a single SME loan application
  POST /api/v1/credit/batch        — Score a batch of applications
  POST /api/v1/capital/calculate   — Compute Basel IV RWA + capital requirement
  POST /api/v1/capital/portfolio   — Aggregate portfolio capital
  POST /api/v1/capital/optimize    — Optimize portfolio allocation
  POST /api/v1/capital/large-exp   — Large Exposure compliance check
  POST /api/v1/capital/irrbb       — IRRBB outlier test
  GET  /api/v1/health              — Health check
  GET  /api/v1/version             — Model version info

Author: Mouhab Douzi — Stage Talan Tunisie, Direction des Risques, 2026
"""

import os
import time
from typing import List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
import numpy as np

# Internal imports
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.capital_calculator import BaselIVCalculator, LoanExposure
from models.credit_scorer import CreditScorer, CreditApplication

# ─── App Initialization ──────────────────────────────────────────────────────

app = FastAPI(
    title="RiskSense API",
    description=(
        "AI-powered SME credit scoring and Basel IV capital engine. "
        "Built for BPI France and similar public investment banks. "
        "Combines ML-based PD prediction with CRR3-compliant RWA calculation."
    ),
    version="1.0.0",
    contact={
        "name": "Mouhab Douzi",
        "email": "mouhab.douzi01@gmail.com",
    },
    license_info={
        "name": "MIT — Commercial use permitted",
    },
    openapi_tags=[
        {"name": "credit", "description": "ML credit risk scoring"},
        {"name": "capital", "description": "Basel IV / CRR3 capital calculation"},
        {"name": "system", "description": "Health and version"},
    ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-load models on first request
_scorer: Optional[CreditScorer] = None
_calculator = BaselIVCalculator(floor_year=2030)


def get_scorer() -> CreditScorer:
    global _scorer
    if _scorer is None:
        artifact_path = os.environ.get("MODEL_PATH", "artifacts/credit_scorer.pkl")
        if os.path.exists(artifact_path):
            _scorer = CreditScorer.load(artifact_path)
        else:
            raise HTTPException(
                status_code=503,
                detail=f"Model not found at {artifact_path}. Run `python train.py` first.",
            )
    return _scorer


# ─── Pydantic Schemas ────────────────────────────────────────────────────────

class CreditApplicationRequest(BaseModel):
    loan_id: str = Field(..., description="Unique identifier for this application")
    annual_revenue: float = Field(..., gt=0, description="Annual revenue in EUR")
    net_income: float = Field(..., description="Net income in EUR")
    total_assets: float = Field(..., gt=0)
    total_debt: float = Field(..., ge=0)
    current_assets: float = Field(..., ge=0)
    current_liabilities: float = Field(..., ge=0)
    ebitda: float = Field(...)
    loan_amount: float = Field(..., gt=0)
    loan_term_months: int = Field(..., ge=1, le=360)
    loan_purpose: str = Field(..., description="investment | working_capital | restructuring | real_estate")
    years_in_business: int = Field(..., ge=0)
    employee_count: int = Field(..., ge=1)
    sector: str = Field(..., description="manufacturing | services | construction | tech | agri | retail")
    region: str = Field("Île-de-France")
    legal_form: str = Field("SAS", description="SAS | SARL | SA | auto-entrepreneur | cooperative")
    existing_credit_score: Optional[float] = Field(None, ge=300, le=850)
    previous_defaults: int = Field(0, ge=0)
    payment_history_score: Optional[float] = Field(None, ge=0, le=100)
    collateral_value: float = Field(0.0, ge=0)
    collateral_type: str = Field("none", description="real_estate | equipment | receivables | none")
    gdp_growth_rate: float = Field(0.012)
    sector_default_rate: float = Field(0.02)
    unemployment_rate: float = Field(0.072)

    class Config:
        schema_extra = {
            "example": {
                "loan_id": "BPI_2026_001",
                "annual_revenue": 2_500_000,
                "net_income": 120_000,
                "total_assets": 3_200_000,
                "total_debt": 1_800_000,
                "current_assets": 800_000,
                "current_liabilities": 650_000,
                "ebitda": 250_000,
                "loan_amount": 500_000,
                "loan_term_months": 60,
                "loan_purpose": "investment",
                "years_in_business": 8,
                "employee_count": 25,
                "sector": "manufacturing",
                "region": "Auvergne-Rhône-Alpes",
                "legal_form": "SARL",
                "existing_credit_score": 680,
                "collateral_value": 350_000,
                "collateral_type": "real_estate",
            }
        }


class CreditScoreResponse(BaseModel):
    loan_id: str
    pd: float
    pd_band: str
    risk_grade: str
    lgd_estimate: float
    expected_loss_eur: float
    confidence: float
    recommendation: str
    decision_rationale: str
    feature_importances: dict
    model_version: str
    processing_time_ms: float


class CapitalRequest(BaseModel):
    loan_id: str
    pd: float = Field(..., ge=0.0003, le=0.9999, description="Probability of Default")
    lgd: float = Field(..., ge=0.0, le=1.0, description="Loss Given Default")
    ead: float = Field(..., gt=0, description="Exposure at Default (EUR)")
    maturity: float = Field(2.5, ge=1.0, le=5.0)
    exposure_type: str = Field("corporate",
        description="corporate | sme_corporate | sme_retail | residential")
    sa_risk_weight: Optional[float] = Field(None, ge=0.0, le=2.0)

    class Config:
        schema_extra = {
            "example": {
                "loan_id": "CORP_001",
                "pd": 0.025,
                "lgd": 0.45,
                "ead": 1_000_000,
                "maturity": 3.0,
                "exposure_type": "corporate",
            }
        }


class CapitalResponse(BaseModel):
    loan_id: str
    pd: float
    lgd: float
    ead: float
    asset_correlation: float
    unexpected_loss_k: float
    rwa_irb: float
    rwa_sa: float
    rwa_effective: float
    floor_binding: bool
    floor_impact: float
    expected_loss: float
    tier1_capital_charge: float
    total_capital_charge: float
    floor_level: float = 0.725
    regulatory_reference: str = "CRR3 Art. 153, 162, 465"


class LargeExposureRequest(BaseModel):
    exposure_ead: float = Field(..., gt=0)
    tier1_capital: float = Field(..., gt=0)
    counterparty_type: str = Field("standard", description="standard | gsib")


class IRRBBRequest(BaseModel):
    eve_decline: float = Field(..., ge=0)
    tier1_capital: float = Field(..., gt=0)


class PortfolioRequest(BaseModel):
    exposures: List[CapitalRequest]


# ─── Credit Endpoints ────────────────────────────────────────────────────────

@app.post("/api/v1/credit/score", response_model=CreditScoreResponse, tags=["credit"])
async def score_credit(req: CreditApplicationRequest):
    """
    Score a single SME loan application.
    Returns PD, risk grade, LGD, expected loss, recommendation, and SHAP-based explanation.
    """
    scorer = get_scorer()
    t0 = time.perf_counter()

    app_obj = CreditApplication(
        annual_revenue=req.annual_revenue,
        net_income=req.net_income,
        total_assets=req.total_assets,
        total_debt=req.total_debt,
        current_assets=req.current_assets,
        current_liabilities=req.current_liabilities,
        ebitda=req.ebitda,
        loan_amount=req.loan_amount,
        loan_term_months=req.loan_term_months,
        loan_purpose=req.loan_purpose,
        years_in_business=req.years_in_business,
        employee_count=req.employee_count,
        sector=req.sector,
        region=req.region,
        legal_form=req.legal_form,
        existing_credit_score=req.existing_credit_score,
        previous_defaults=req.previous_defaults,
        payment_history_score=req.payment_history_score,
        collateral_value=req.collateral_value,
        collateral_type=req.collateral_type,
        gdp_growth_rate=req.gdp_growth_rate,
        sector_default_rate=req.sector_default_rate,
        unemployment_rate=req.unemployment_rate,
    )

    score = scorer.score(app_obj)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    return CreditScoreResponse(
        loan_id=req.loan_id,
        pd=score.pd,
        pd_band=score.pd_band,
        risk_grade=score.risk_grade,
        lgd_estimate=score.lgd_estimate,
        expected_loss_eur=score.expected_loss_eur,
        confidence=score.confidence,
        recommendation=score.recommendation,
        decision_rationale=score.decision_rationale,
        feature_importances=score.feature_importances,
        model_version=score.model_version,
        processing_time_ms=round(elapsed_ms, 2),
    )


@app.post("/api/v1/credit/batch", tags=["credit"])
async def score_batch(requests: List[CreditApplicationRequest]):
    """Score a batch of SME applications in a single call."""
    if len(requests) > 1000:
        raise HTTPException(400, "Maximum batch size is 1000 applications.")
    results = [await score_credit(r) for r in requests]
    return {
        "count": len(results),
        "scores": [r.dict() for r in results],
        "summary": {
            "mean_pd": round(float(np.mean([r.pd for r in results])), 4),
            "approve_count": sum(1 for r in results if r.recommendation == "APPROVE"),
            "review_count": sum(1 for r in results if r.recommendation == "REVIEW"),
            "reject_count": sum(1 for r in results if r.recommendation == "REJECT"),
        },
    }


# ─── Capital Endpoints ────────────────────────────────────────────────────────

@app.post("/api/v1/capital/calculate", response_model=CapitalResponse, tags=["capital"])
async def calculate_capital(req: CapitalRequest):
    """
    Compute Basel IV / CRR3-compliant RWA and capital requirement
    for a single loan exposure. Includes output floor application.
    """
    result = _calculator.calculate_single(
        loan_id=req.loan_id,
        pd=req.pd,
        lgd=req.lgd,
        ead=req.ead,
        maturity=req.maturity,
        exposure_type=req.exposure_type,
        sa_risk_weight=req.sa_risk_weight,
    )
    return CapitalResponse(
        loan_id=result.loan_id,
        pd=result.pd,
        lgd=result.lgd,
        ead=result.ead,
        asset_correlation=round(result.asset_correlation, 6),
        unexpected_loss_k=round(result.unexpected_loss_k, 6),
        rwa_irb=round(result.rwa_irb, 2),
        rwa_sa=round(result.rwa_sa, 2),
        rwa_effective=round(result.rwa_effective, 2),
        floor_binding=result.floor_binding,
        floor_impact=round(result.floor_impact, 2),
        expected_loss=round(result.expected_loss, 2),
        tier1_capital_charge=round(result.tier1_capital_charge, 2),
        total_capital_charge=round(result.total_capital_charge, 2),
    )


@app.post("/api/v1/capital/portfolio", tags=["capital"])
async def calculate_portfolio(req: PortfolioRequest):
    """Aggregate capital calculation for a loan portfolio."""
    exposures = [
        LoanExposure(
            loan_id=e.loan_id, pd=e.pd, lgd=e.lgd, ead=e.ead,
            maturity=e.maturity, exposure_type=e.exposure_type,
            risk_weight_sa=e.sa_risk_weight,
        )
        for e in req.exposures
    ]
    portfolio = _calculator.calculate_portfolio(exposures)
    return {
        "total_ead": round(portfolio.total_ead, 2),
        "total_rwa_irb": round(portfolio.total_rwa_irb, 2),
        "total_rwa_sa": round(portfolio.total_rwa_sa, 2),
        "total_rwa_effective": round(portfolio.total_rwa_effective, 2),
        "total_expected_loss": round(portfolio.total_expected_loss, 2),
        "total_tier1_capital_required": round(portfolio.total_tier1_capital, 2),
        "total_capital_required": round(portfolio.total_capital, 2),
        "average_pd_weighted": round(portfolio.average_pd_weighted, 4),
        "output_floor_impact": round(portfolio.output_floor_impact, 2),
        "floor_binding_pct": round(portfolio.floor_binding_pct, 4),
        "exposure_count": len(portfolio.exposures),
        "regulatory_reference": "CRR3 Art. 92, 153, 162, 465",
    }


@app.post("/api/v1/capital/large-exposure", tags=["capital"])
async def check_large_exposure(req: LargeExposureRequest):
    """CRR3 Art. 387–403 Large Exposure compliance check."""
    return _calculator.check_large_exposure(
        exposure_ead=req.exposure_ead,
        tier1_capital=req.tier1_capital,
        counterparty_type=req.counterparty_type,
    )


@app.post("/api/v1/capital/irrbb", tags=["capital"])
async def check_irrbb(req: IRRBBRequest):
    """IRRBB outlier test — CRR3/CRD6 + BCBS d368. EVE decline > 15% T1 = outlier."""
    return _calculator.irrbb_outlier_test(
        eve_decline=req.eve_decline,
        tier1_capital=req.tier1_capital,
    )


# ─── System ──────────────────────────────────────────────────────────────────

@app.get("/api/v1/health", tags=["system"])
async def health():
    return {
        "status": "operational",
        "model_loaded": _scorer is not None,
        "calculator_floor": f"{_calculator.output_floor:.1%}",
    }


@app.get("/api/v1/version", tags=["system"])
async def version():
    return {
        "api_version": "1.0.0",
        "model_version": CreditScorer.MODEL_VERSION,
        "regulatory_framework": "CRR3 (EU 2024/1623) + BCBS d424",
        "output_floor": _calculator.output_floor,
        "author": "Mouhab Douzi — Talan Tunisie 2026",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
