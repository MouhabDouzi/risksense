"""
RiskSense Dashboard
====================
Interactive Streamlit dashboard for:
  - Live credit scoring (SME loan application input)
  - Basel IV capital calculator
  - Portfolio analytics
  - Feature importance visualization

Run: streamlit run risksense/dashboard/app.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

from risksense.models.capital_calculator import BaselIVCalculator
from risksense.models.credit_scorer import CreditScorer, CreditApplication

# ─── Page Config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RiskSense — AI Credit Risk",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main { background-color: #060D1A; color: #E2E8F0; }
  .metric-card { background: #0D1627; border: 1px solid #1E3A5F; border-radius: 8px; padding: 16px; }
  .approve { color: #10B981; font-weight: bold; }
  .review  { color: #F59E0B; font-weight: bold; }
  .reject  { color: #EF4444; font-weight: bold; }
  .stButton > button { background: #00D4FF; color: #060D1A; font-weight: bold; border-radius: 6px; }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.shields.io/badge/RiskSense-v1.0-00D4FF?style=for-the-badge")
    st.markdown("**AI Credit & Capital Engine**")
    st.markdown("*BPI France × Talan Tunisie*")
    st.divider()
    page = st.radio("Navigation", [
        "🎯 Credit Scorer",
        "🧮 Capital Calculator",
        "📊 Portfolio Analytics",
        "📚 Documentation",
    ])

# ─── Load Models ─────────────────────────────────────────────────────────────

@st.cache_resource
def load_models():
    calc = BaselIVCalculator(floor_year=2030)
    scorer = None
    model_path = "artifacts/credit_scorer.pkl"
    if os.path.exists(model_path):
        try:
            scorer = CreditScorer.load(model_path)
        except Exception:
            scorer = None
    return scorer, calc

scorer, calc = load_models()

# ─── Page: Credit Scorer ─────────────────────────────────────────────────────
if "Credit Scorer" in page:
    st.title("🎯 SME Credit Scorer")
    st.markdown("AI-powered probability of default estimation for SME loan applications")

    if scorer is None:
        st.warning("⚠️ Model not loaded. Run `python train.py` to train the model first.")
        st.code("python risksense/train.py --samples 10000")
        # Demo mode with synthetic PD
        use_demo = True
    else:
        use_demo = False

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Business Profile")
        annual_revenue = st.number_input("Annual Revenue (EUR)", min_value=50_000, value=2_500_000, step=100_000)
        net_income = st.number_input("Net Income (EUR)", value=120_000, step=10_000)
        total_assets = st.number_input("Total Assets (EUR)", min_value=10_000, value=3_200_000, step=100_000)
        total_debt = st.number_input("Total Debt (EUR)", min_value=0, value=1_800_000, step=100_000)
        ebitda = st.number_input("EBITDA (EUR)", value=250_000, step=10_000)
        years = st.slider("Years in Business", 0, 50, 8)
        employees = st.slider("Employee Count", 1, 499, 25)

    with col2:
        st.subheader("Loan Details")
        loan_amount = st.number_input("Loan Amount (EUR)", min_value=10_000, value=500_000, step=10_000)
        loan_term = st.selectbox("Loan Term", [12, 24, 36, 48, 60, 84, 120], index=4)
        loan_purpose = st.selectbox("Loan Purpose", ["investment", "working_capital", "restructuring", "real_estate"])
        sector = st.selectbox("Sector", ["manufacturing", "services", "construction", "tech", "agri", "retail"])
        legal_form = st.selectbox("Legal Form", ["SAS", "SARL", "SA", "auto-entrepreneur", "cooperative"])

        st.subheader("Collateral")
        collateral_type = st.selectbox("Collateral Type", ["real_estate", "equipment", "receivables", "none"])
        collateral_value = st.number_input("Collateral Value (EUR)", min_value=0, value=350_000, step=50_000)

    with col3:
        st.subheader("Credit History")
        credit_score = st.slider("Credit Score", 300, 850, 680)
        prev_defaults = st.number_input("Previous Defaults", 0, 10, 0)
        payment_score = st.slider("Payment History Score", 0, 100, 85)

        st.subheader("Balance Sheet Details")
        current_assets = st.number_input("Current Assets (EUR)", min_value=0, value=800_000, step=50_000)
        current_liabilities = st.number_input("Current Liabilities (EUR)", min_value=0, value=650_000, step=50_000)

    st.divider()

    if st.button("🔍 Score Application", use_container_width=True):
        if use_demo:
            # Demo: compute a heuristic PD
            leverage = total_debt / max(total_assets, 1)
            cr = current_assets / max(current_liabilities, 1)
            margin = net_income / max(annual_revenue, 1)
            loan_burden = loan_amount / max(annual_revenue, 1)
            cs_norm = credit_score / 850

            raw = 0.15 + 0.4*leverage - 0.3*(cr-1)*0.1 - 0.2*margin + 0.2*loan_burden - 0.15*cs_norm + 0.05*prev_defaults
            pd_val = max(0.001, min(0.99, raw))
            lgd_val = 0.45 if collateral_type == "none" else 0.25
            el = pd_val * lgd_val * loan_amount

            grades = [(0.001,"AAA"),(0.002,"AA"),(0.005,"A"),(0.010,"BBB"),(0.025,"BB"),(0.075,"B"),(0.2,"CCC"),(1.0,"D")]
            grade = next(g for t,g in grades if pd_val <= t)
            rec = "APPROVE" if pd_val < 0.025 else ("REVIEW" if pd_val < 0.1 else "REJECT")
            fi = {"leverage_ratio": 0.18, "current_ratio": 0.15, "loan_to_revenue": 0.14, "net_margin": 0.12, "credit_score_normalized": 0.11}
        else:
            app = CreditApplication(
                annual_revenue=annual_revenue, net_income=net_income,
                total_assets=total_assets, total_debt=total_debt,
                current_assets=current_assets, current_liabilities=current_liabilities,
                ebitda=ebitda, loan_amount=loan_amount, loan_term_months=loan_term,
                loan_purpose=loan_purpose, years_in_business=years, employee_count=employees,
                sector=sector, region="Île-de-France", legal_form=legal_form,
                existing_credit_score=float(credit_score), previous_defaults=prev_defaults,
                payment_history_score=float(payment_score),
                collateral_value=float(collateral_value), collateral_type=collateral_type,
            )
            result = scorer.score(app)
            pd_val = result.pd
            lgd_val = result.lgd_estimate
            el = result.expected_loss_eur
            grade = result.risk_grade
            rec = result.recommendation
            fi = result.feature_importances

        # ── Results ──
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Probability of Default", f"{pd_val:.2%}", delta=None)
        c2.metric("Risk Grade", grade)
        c3.metric("LGD Estimate", f"{lgd_val:.1%}")
        c4.metric("Expected Loss", f"€{el:,.0f}")

        rec_color = {"APPROVE": "🟢", "REVIEW": "🟡", "REJECT": "🔴"}
        st.markdown(f"### Decision: {rec_color.get(rec, '')} **{rec}**")

        # Basel IV Capital
        cap = calc.calculate_single("DEMO", pd_val, lgd_val, float(loan_amount))
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("RWA (CRR3 IRB)", f"€{cap.rwa_irb:,.0f}")
        col_b.metric("RWA (Floored)", f"€{cap.rwa_effective:,.0f}")
        col_c.metric("T1 Capital Required (7%)", f"€{cap.tier1_capital_charge:,.0f}")

        if cap.floor_binding:
            st.info(f"⚠️ **Output floor active**: RWA_IRB < 72.5% × RWA_SA — floor adds €{cap.floor_impact:,.0f} in RWA (CRR3 Art. 465)")

        # Feature importance chart
        fi_sorted = dict(sorted(fi.items(), key=lambda x: -x[1])[:10])
        fig = go.Figure(go.Bar(
            x=list(fi_sorted.values()),
            y=list(fi_sorted.keys()),
            orientation="h",
            marker_color="#00D4FF",
        ))
        fig.update_layout(
            title="Top 10 Decision Drivers (Feature Importance)",
            xaxis_title="Importance",
            plot_bgcolor="#0D1627",
            paper_bgcolor="#0D1627",
            font_color="#E2E8F0",
            height=320,
        )
        st.plotly_chart(fig, use_container_width=True)

# ─── Page: Capital Calculator ─────────────────────────────────────────────────
elif "Capital Calculator" in page:
    st.title("🧮 Basel IV Capital Calculator")
    st.markdown("CRR3-compliant RWA calculation with output floor (Art. 465)")

    col1, col2 = st.columns(2)
    with col1:
        pd_input = st.slider("Probability of Default (PD)", 0.001, 0.50, 0.025, 0.001, format="%.3f")
        lgd_input = st.slider("Loss Given Default (LGD)", 0.05, 1.0, 0.45, 0.01, format="%.2f")
        ead_input = st.number_input("Exposure at Default (EUR)", min_value=10_000, value=1_000_000, step=50_000)

    with col2:
        maturity_input = st.slider("Effective Maturity (years)", 1.0, 5.0, 2.5, 0.5)
        exposure_type = st.selectbox("Exposure Type", ["corporate", "sme_corporate", "sme_retail", "residential"])
        sa_rw = st.slider("SA Risk Weight", 0.10, 1.50, 1.00, 0.05, format="%.2f")

    result = calc.calculate_single("CAL", pd_input, lgd_input, ead_input, maturity_input, exposure_type, sa_rw)

    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Asset Correlation (R)", f"{result.asset_correlation:.4f}")
    c2.metric("Capital Req. (K)", f"{result.unexpected_loss_k:.4f}")
    c3.metric("Maturity Adjustment", f"{result.maturity_adjustment:.4f}")
    c4.metric("Floor Binding", "YES ⚠️" if result.floor_binding else "NO ✓")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("RWA (IRB)", f"€{result.rwa_irb:,.0f}")
    c6.metric("RWA (SA × 72.5%)", f"€{result.rwa_sa * 0.725:,.0f}")
    c7.metric("RWA Effective", f"€{result.rwa_effective:,.0f}")
    c8.metric("Total Capital Required", f"€{result.total_capital_charge:,.0f}")

    # Output floor visualization
    rwa_range = np.linspace(0.001, 0.30, 100)
    rwa_irb_arr = [calc.calculate_single("x", p, lgd_input, ead_input, maturity_input, exposure_type).rwa_irb for p in rwa_range]
    rwa_floor_arr = [max(r, calc.output_floor * sa_rw * ead_input) for r in rwa_irb_arr]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rwa_range*100, y=rwa_irb_arr, name="RWA (IRB)", line=dict(color="#00D4FF")))
    fig.add_trace(go.Scatter(x=rwa_range*100, y=rwa_floor_arr, name="RWA (Floored)", line=dict(color="#10B981", dash="dash")))
    fig.add_vline(x=pd_input*100, line_color="#F59E0B", line_dash="dot", annotation_text=f"Current PD: {pd_input:.2%}")
    fig.update_layout(
        title="RWA vs PD: IRB vs Output Floor (CRR3 Art. 465)",
        xaxis_title="PD (%)", yaxis_title="RWA (EUR)",
        plot_bgcolor="#0D1627", paper_bgcolor="#0D1627",
        font_color="#E2E8F0", height=350,
    )
    st.plotly_chart(fig, use_container_width=True)

# ─── Page: Portfolio Analytics ────────────────────────────────────────────────
elif "Portfolio Analytics" in page:
    st.title("📊 Portfolio Analytics")
    st.markdown("Simulate a BPI France-style SME loan portfolio")

    n_loans = st.slider("Number of loans in portfolio", 10, 200, 50)
    rng = np.random.RandomState(42)

    pds = rng.beta(1.5, 8, n_loans)
    lgds = rng.uniform(0.25, 0.75, n_loans)
    eads = rng.lognormal(13, 0.8, n_loans)
    sectors = rng.choice(["manufacturing","services","construction","tech","retail"], n_loans)

    from risksense.models.capital_calculator import LoanExposure
    exposures = [
        LoanExposure(f"L{i}", pds[i], lgds[i], eads[i], 2.5, "sme_corporate")
        for i in range(n_loans)
    ]
    portfolio = calc.calculate_portfolio(exposures)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total EAD", f"€{portfolio.total_ead/1e6:.1f}M")
    col2.metric("Total RWA (Effective)", f"€{portfolio.total_rwa_effective/1e6:.1f}M")
    col3.metric("Capital Required (8%)", f"€{portfolio.total_capital/1e6:.1f}M")
    col4.metric("Output Floor Impact", f"€{portfolio.output_floor_impact/1e6:.1f}M")

    fig = px.histogram(
        pd.DataFrame({"PD": pds, "Sector": sectors}),
        x="PD", color="Sector", nbins=30,
        title="PD Distribution by Sector",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(plot_bgcolor="#0D1627", paper_bgcolor="#0D1627", font_color="#E2E8F0")
    st.plotly_chart(fig, use_container_width=True)

# ─── Page: Documentation ─────────────────────────────────────────────────────
elif "Documentation" in page:
    st.title("📚 RiskSense Documentation")
    st.markdown("""
## Architecture

```
RiskSense/
├── models/
│   ├── credit_scorer.py      XGBoost + LightGBM + PyTorch ensemble
│   └── capital_calculator.py Basel IV CRR3 ASRF model
├── api/
│   └── main.py               FastAPI REST endpoints
├── dashboard/
│   └── app.py                This Streamlit interface
├── data/
│   └── generate_data.py      Synthetic SME data generator
└── train.py                  Training pipeline
```

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/credit/score` | POST | Score single SME application |
| `/api/v1/credit/batch` | POST | Batch scoring (up to 1000) |
| `/api/v1/capital/calculate` | POST | Basel IV RWA single exposure |
| `/api/v1/capital/portfolio` | POST | Portfolio aggregate capital |
| `/api/v1/capital/large-exposure` | POST | Large Exposure check (Art. 395) |
| `/api/v1/capital/irrbb` | POST | IRRBB outlier test (d368) |

## Regulatory Framework

- **CRR3 (EU 2024/1623)** — Capital Requirements Regulation 3
- **Basel IV (BCBS d424)** — IRB ASRF model, output floor 72.5%
- **BCBS d368** — IRRBB standards (SVB 2023 lesson)
- **CRR3 Art. 387–403** — Large Exposure Framework

## Commercial Deployment

This system enables BPI France to:
1. **Automate** SME credit assessment (manual → 50ms API call)
2. **Comply** with Basel IV output floor from January 2025
3. **Explain** credit decisions (SHAP importances for regulatory audit)
4. **Optimize** portfolio capital allocation under CRR3 constraints
    """)
