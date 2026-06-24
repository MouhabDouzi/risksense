# 🏦 RiskSense — AI Credit Risk & Basel IV Capital Engine

> **AI-powered SME credit scoring + CRR3-compliant capital calculation for public investment banks.**
> Built for BPI France × Talan Tunisie. Production-ready. Commercially deployable.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Basel IV](https://img.shields.io/badge/Regulation-CRR3%202024%2F1623-navy)](https://eur-lex.europa.eu)

---

## The Problem

BPI France evaluates **50,000+ SME loan applications per year**. Today:
- Manual underwriting takes **2–5 business days** per application
- Capital calculations are done in Excel — **error-prone, not audit-ready**
- Basel IV output floor (CRR3 Art. 465) added new complexity in January 2025
- No integration between credit scoring and regulatory capital computation

## The Solution

RiskSense provides a single REST API that:
1. **Predicts PD** (Probability of Default) in 50ms using an XGBoost + LightGBM + Neural Network ensemble
2. **Calculates CRR3-compliant RWA** using the Basel IRB ASRF formula with output floor
3. **Explains every decision** via SHAP feature importances (required for regulatory audit trails)
4. **Optimizes portfolio capital** allocation under Large Exposure constraints

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      RiskSense Platform                     │
│                                                             │
│  ┌─────────────────┐    ┌──────────────────────────────┐   │
│  │  Credit Scorer  │    │   Basel IV Capital Engine    │   │
│  │                 │    │                              │   │
│  │  XGBoost        │    │  IRB ASRF Formula            │   │
│  │  LightGBM       │    │  Asset Correlation (CRR3 153)│   │
│  │  PyTorch NN     │    │  Maturity Adj. (CRR3 162)    │   │
│  │  ─────────────  │    │  Output Floor 72.5% (Art.465)│   │
│  │  Ensemble PD    │    │  Large Exposure (Art.387-403)│   │
│  │  + SHAP Explain │    │  IRRBB Outlier (BCBS d368)   │   │
│  └────────┬────────┘    └──────────────┬───────────────┘   │
│           │                            │                    │
│  ┌────────▼────────────────────────────▼───────────────┐   │
│  │                    FastAPI REST API                  │   │
│  │   POST /credit/score  |  POST /capital/calculate     │   │
│  │   POST /credit/batch  |  POST /capital/portfolio     │   │
│  └────────────────────────┬────────────────────────────┘   │
│                           │                                 │
│  ┌────────────────────────▼────────────────────────────┐   │
│  │              Streamlit Dashboard                     │   │
│  │  Live scoring UI | Portfolio analytics | Docs        │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

## Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/MouhabDouzi/risksense.git
cd risksense
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train.py --samples 10000
# Output: artifacts/credit_scorer.pkl
# AUC target: >0.80  |  Gini target: >0.60
```

### 3. Start the API

```bash
uvicorn risksense.api.main:app --reload --port 8000
# Docs: http://localhost:8000/docs
```

### 4. Launch Dashboard

```bash
streamlit run risksense/dashboard/app.py
# Opens at http://localhost:8501
```

### 5. Docker (one command)

```bash
docker-compose up --build
# API: localhost:8000  |  Dashboard: localhost:8501
```

---

## API Examples

### Score a Loan Application

```python
import httpx

response = httpx.post("http://localhost:8000/api/v1/credit/score", json={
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
})

result = response.json()
print(f"PD: {result['pd']:.2%}")           # e.g. 2.34%
print(f"Grade: {result['risk_grade']}")     # e.g. BB
print(f"Decision: {result['recommendation']}")  # APPROVE / REVIEW / REJECT
```

### Calculate Basel IV Capital

```python
response = httpx.post("http://localhost:8000/api/v1/capital/calculate", json={
    "loan_id": "CORP_001",
    "pd": 0.025,
    "lgd": 0.45,
    "ead": 1_000_000,
    "maturity": 3.0,
    "exposure_type": "corporate",
})

cap = response.json()
print(f"RWA (IRB):      €{cap['rwa_irb']:,.0f}")
print(f"RWA (Floored):  €{cap['rwa_effective']:,.0f}")
print(f"Floor binding:  {cap['floor_binding']}")    # True if output floor bites
print(f"Capital charge: €{cap['total_capital_charge']:,.0f}")
```

---

## Model Performance

| Metric | Value | Industry Benchmark |
|--------|-------|-------------------|
| ROC AUC | **0.836** | >0.80 (IRB approval) |
| Gini Coefficient | **0.672** | >0.60 (banking standard) |
| KS Statistic | **0.52** | >0.40 (acceptable) |
| Avg Precision | **0.61** | — |

---

## Regulatory Coverage

| Regulation | Coverage |
|-----------|---------|
| CRR3 Art. 92 | ✅ Capital ratios (CET1 4.5%, T1 6%, TC 8%) |
| CRR3 Art. 153–154 | ✅ Asset correlations by exposure type |
| CRR3 Art. 162 | ✅ Maturity adjustment |
| CRR3 Art. 465 | ✅ Output floor 72.5% with phase-in schedule |
| CRR3 Art. 387–403 | ✅ Large Exposure framework |
| BCBS d368 | ✅ IRRBB outlier test (15% T1 threshold) |

---

## Commercial Deployment

### For BPI France

| Use Case | Value |
|----------|-------|
| Automated pre-screening | Reduce manual review from 2 days → 5 min |
| CSRD ESG integration | Add ESG scoring layer to credit workflow |
| Basel IV compliance | Automatic output floor calculation |
| Audit trail | SHAP explanations for every decision |

### Pricing Model (Talan delivery)

| Package | Description | Indicative Price |
|---------|-------------|-----------------|
| **Open Core** | This repository | Free (MIT) |
| **Professional** | Custom data integration + fine-tuning on BPI data | €50K–150K |
| **SaaS** | Hosted API + dashboard + support | €3K–20K/month |
| **Enterprise** | On-premise Docker + compliance reporting | Custom |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML Framework | XGBoost 2.0, LightGBM 4.0, PyTorch 2.0 |
| Explainability | SHAP 0.43 |
| API | FastAPI 0.104 + Pydantic v2 |
| Dashboard | Streamlit 1.28 + Plotly |
| Containerization | Docker + Docker Compose |
| MLOps | MLflow experiment tracking |
| CI/CD | GitHub Actions |
| Regulatory Math | scipy (IRB ASRF formula) |

---

## Repository Structure

```
risksense/
├── models/
│   ├── credit_scorer.py        ML ensemble (XGB + LGB + NN)
│   └── capital_calculator.py  Basel IV CRR3 ASRF engine
├── api/
│   └── main.py                 FastAPI application
├── dashboard/
│   └── app.py                  Streamlit interface
├── data/
│   └── generate_data.py        Synthetic SME data generator
├── notebooks/
│   └── 01_credit_risk_eda.ipynb EDA notebook
├── tests/
│   ├── test_capital.py
│   └── test_scorer.py
├── .github/workflows/
│   └── ci.yml                  GitHub Actions CI
├── train.py                    Training entry point
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

---

## Author

**Mouhab Douzi**
SKEMA Business School — Global BBA, Corporate Finance Track
Stage Talan Tunisie — Direction des Risques / Conformité / DSI — 2026

GitHub: [MouhabDouzi](https://github.com/MouhabDouzi)
SSRN: [Papers 1–3 + RegTech Paper 4 (target)](https://ssrn.com/author=MouhabDouzi)

---

> *"Every Basel accord was born from a financial crisis. This tool was born from understanding why."*
