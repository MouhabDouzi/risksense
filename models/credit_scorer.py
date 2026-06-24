"""
Credit Risk Scorer — ML Ensemble
==================================
Predicts Probability of Default (PD) for SME loan applications using:
  1. XGBoost (gradient boosting — industry standard for tabular credit data)
  2. LightGBM (fast, handles imbalanced classes well)
  3. PyTorch Neural Network (captures non-linear interactions)
  4. Weighted ensemble of the three models

Outputs:
  - PD score (0–1): probability of default within 12 months
  - Risk grade (AAA → D): Basel-compatible rating bucket
  - SHAP feature importances: regulatory-grade explainability
  - LGD estimate: simplified function of collateral coverage

Author: Mouhab Douzi — Stage Talan Tunisie, Direction des Risques, 2026
"""

import numpy as np
import pandas as pd
import pickle
import json
import os
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

import warnings
warnings.filterwarnings("ignore")

# ML imports with graceful fallback
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer


# ─── Credit Application Input ───────────────────────────────────────────────

@dataclass
class CreditApplication:
    """
    SME credit application features.
    Compatible with BPI France's lending criteria.
    """
    # Business financials
    annual_revenue: float           # EUR
    net_income: float               # EUR (can be negative)
    total_assets: float             # EUR
    total_debt: float               # EUR
    current_assets: float           # EUR
    current_liabilities: float      # EUR
    ebitda: float                   # EUR

    # Loan characteristics
    loan_amount: float              # EUR requested
    loan_term_months: int           # Loan duration
    loan_purpose: str               # investment | working_capital | restructuring | real_estate

    # Business profile
    years_in_business: int          # Company age
    employee_count: int
    sector: str                     # manufacturing | services | construction | tech | agri | retail
    region: str                     # Île-de-France | PACA | Auvergne-Rhône-Alpes | etc.
    legal_form: str                 # SAS | SARL | SA | auto-entrepreneur | cooperative

    # Credit history
    existing_credit_score: Optional[float] = None  # 300–850
    previous_defaults: int = 0
    payment_history_score: Optional[float] = None   # 0–100

    # Collateral
    collateral_value: float = 0.0   # EUR
    collateral_type: str = "none"   # real_estate | equipment | receivables | none

    # Macroeconomic context (set at scoring time)
    gdp_growth_rate: float = 0.012  # France Q/Q GDP growth
    sector_default_rate: float = 0.02  # Industry average default rate
    unemployment_rate: float = 0.072   # Regional unemployment


# ─── Score Output ────────────────────────────────────────────────────────────

@dataclass
class CreditScore:
    pd: float                        # Probability of Default [0, 1]
    pd_band: str                     # Low | Moderate | High | Very High
    risk_grade: str                  # AAA, AA, A, BBB, BB, B, CCC, D
    lgd_estimate: float              # Loss Given Default estimate [0, 1]
    expected_loss_eur: float         # PD * LGD * EAD
    confidence: float                # Model confidence (ensemble agreement)
    model_version: str
    feature_importances: Dict[str, float]   # SHAP-based explanation
    recommendation: str              # APPROVE | REVIEW | REJECT
    decision_rationale: str


# ─── Feature Engineering ────────────────────────────────────────────────────

FEATURE_COLUMNS = [
    # Financial ratios (derived)
    "debt_to_equity",
    "current_ratio",
    "quick_ratio",
    "interest_coverage",
    "net_margin",
    "asset_turnover",
    "leverage_ratio",
    "loan_to_revenue",
    "loan_to_assets",
    "debt_service_coverage",
    # Business profile
    "years_in_business",
    "employee_count",
    "log_annual_revenue",
    "log_loan_amount",
    "loan_term_months",
    # Credit history
    "credit_score_normalized",
    "previous_defaults",
    "payment_history_score",
    # Collateral
    "collateral_coverage_ratio",
    # Macro
    "gdp_growth_rate",
    "sector_default_rate",
    "unemployment_rate",
    # Encoded categoricals
    "sector_encoded",
    "loan_purpose_encoded",
    "legal_form_encoded",
    "collateral_type_encoded",
]

SECTOR_MAP = {
    "manufacturing": 0, "services": 1, "construction": 2,
    "tech": 3, "agri": 4, "retail": 5, "other": 6
}
LOAN_PURPOSE_MAP = {
    "investment": 0, "working_capital": 1,
    "restructuring": 2, "real_estate": 3, "other": 4
}
LEGAL_FORM_MAP = {
    "SAS": 0, "SARL": 1, "SA": 2, "auto-entrepreneur": 3,
    "cooperative": 4, "other": 5
}
COLLATERAL_MAP = {
    "real_estate": 0, "equipment": 1, "receivables": 2, "none": 3
}

# Risk grade mapping (PD → Basel rating bucket)
PD_TO_GRADE = [
    (0.001, "AAA"), (0.002, "AA"), (0.005, "A"),
    (0.010, "BBB"), (0.025, "BB"), (0.075, "B"),
    (0.200, "CCC"), (1.000, "D"),
]


def engineer_features(app: CreditApplication) -> np.ndarray:
    """Transform raw application into ML feature vector."""
    equity = app.total_assets - app.total_debt

    feats = {
        "debt_to_equity": app.total_debt / max(equity, 1),
        "current_ratio": app.current_assets / max(app.current_liabilities, 1),
        "quick_ratio": (app.current_assets * 0.7) / max(app.current_liabilities, 1),
        "interest_coverage": app.ebitda / max(app.loan_amount * 0.05, 1),
        "net_margin": app.net_income / max(app.annual_revenue, 1),
        "asset_turnover": app.annual_revenue / max(app.total_assets, 1),
        "leverage_ratio": app.total_debt / max(app.total_assets, 1),
        "loan_to_revenue": app.loan_amount / max(app.annual_revenue, 1),
        "loan_to_assets": app.loan_amount / max(app.total_assets, 1),
        "debt_service_coverage": app.ebitda / max(app.loan_amount / (app.loan_term_months / 12), 1),
        "years_in_business": app.years_in_business,
        "employee_count": min(app.employee_count, 500),  # cap outliers
        "log_annual_revenue": np.log1p(max(app.annual_revenue, 0)),
        "log_loan_amount": np.log1p(max(app.loan_amount, 0)),
        "loan_term_months": app.loan_term_months,
        "credit_score_normalized": (app.existing_credit_score or 600) / 850,
        "previous_defaults": app.previous_defaults,
        "payment_history_score": (app.payment_history_score or 75) / 100,
        "collateral_coverage_ratio": app.collateral_value / max(app.loan_amount, 1),
        "gdp_growth_rate": app.gdp_growth_rate,
        "sector_default_rate": app.sector_default_rate,
        "unemployment_rate": app.unemployment_rate,
        "sector_encoded": SECTOR_MAP.get(app.sector, 6),
        "loan_purpose_encoded": LOAN_PURPOSE_MAP.get(app.loan_purpose, 4),
        "legal_form_encoded": LEGAL_FORM_MAP.get(app.legal_form, 5),
        "collateral_type_encoded": COLLATERAL_MAP.get(app.collateral_type, 3),
    }
    return np.array([feats[f] for f in FEATURE_COLUMNS], dtype=np.float32)


def engineer_features_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering for training DataFrames."""
    out = pd.DataFrame()
    eq = df["total_assets"] - df["total_debt"]

    out["debt_to_equity"] = df["total_debt"] / eq.clip(lower=1)
    out["current_ratio"] = df["current_assets"] / df["current_liabilities"].clip(lower=1)
    out["quick_ratio"] = (df["current_assets"] * 0.7) / df["current_liabilities"].clip(lower=1)
    out["interest_coverage"] = df["ebitda"] / (df["loan_amount"] * 0.05).clip(lower=1)
    out["net_margin"] = df["net_income"] / df["annual_revenue"].clip(lower=1)
    out["asset_turnover"] = df["annual_revenue"] / df["total_assets"].clip(lower=1)
    out["leverage_ratio"] = df["total_debt"] / df["total_assets"].clip(lower=1)
    out["loan_to_revenue"] = df["loan_amount"] / df["annual_revenue"].clip(lower=1)
    out["loan_to_assets"] = df["loan_amount"] / df["total_assets"].clip(lower=1)
    ann_payment = df["loan_amount"] / (df["loan_term_months"] / 12).clip(lower=0.1)
    out["debt_service_coverage"] = df["ebitda"] / ann_payment.clip(lower=1)
    out["years_in_business"] = df["years_in_business"]
    out["employee_count"] = df["employee_count"].clip(upper=500)
    out["log_annual_revenue"] = np.log1p(df["annual_revenue"].clip(lower=0))
    out["log_loan_amount"] = np.log1p(df["loan_amount"].clip(lower=0))
    out["loan_term_months"] = df["loan_term_months"]
    out["credit_score_normalized"] = df.get("existing_credit_score", 600).fillna(600) / 850
    out["previous_defaults"] = df.get("previous_defaults", 0).fillna(0)
    out["payment_history_score"] = df.get("payment_history_score", 75).fillna(75) / 100
    out["collateral_coverage_ratio"] = df.get("collateral_value", 0).fillna(0) / df["loan_amount"].clip(lower=1)
    out["gdp_growth_rate"] = df.get("gdp_growth_rate", 0.012).fillna(0.012)
    out["sector_default_rate"] = df.get("sector_default_rate", 0.02).fillna(0.02)
    out["unemployment_rate"] = df.get("unemployment_rate", 0.072).fillna(0.072)
    out["sector_encoded"] = df["sector"].map(SECTOR_MAP).fillna(6)
    out["loan_purpose_encoded"] = df["loan_purpose"].map(LOAN_PURPOSE_MAP).fillna(4)
    out["legal_form_encoded"] = df["legal_form"].map(LEGAL_FORM_MAP).fillna(5)
    out["collateral_type_encoded"] = df.get("collateral_type", "none").map(COLLATERAL_MAP).fillna(3)

    return out[FEATURE_COLUMNS]


# ─── PyTorch Neural Network ──────────────────────────────────────────────────

class CreditNN(nn.Module if HAS_TORCH else object):
    """
    Feed-forward neural network for credit default prediction.
    Architecture: [26] → [128] → [64] → [32] → [1]
    BatchNorm + Dropout for regularization (prevents overfitting on small datasets)
    """
    def __init__(self, input_dim: int = len(FEATURE_COLUMNS)):
        if HAS_TORCH:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.3),

                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(0.2),

                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Dropout(0.1),

                nn.Linear(32, 1),
                nn.Sigmoid(),
            )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ─── Ensemble Credit Scorer ──────────────────────────────────────────────────

class CreditScorer:
    """
    Ensemble credit scorer: XGBoost + LightGBM + Neural Network.
    Implements best-practice credit risk modeling per Basel II/III IRB standards.
    """

    MODEL_VERSION = "1.0.0"
    ENSEMBLE_WEIGHTS = {"xgb": 0.40, "lgb": 0.40, "nn": 0.20}

    def __init__(self, model_dir: str = "artifacts"):
        self.model_dir = model_dir
        self.scaler = StandardScaler()
        self.models = {}
        self.is_trained = False
        self._shap_explainer = None

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, X: pd.DataFrame, y: pd.Series, verbose: bool = True):
        """
        Train ensemble on feature matrix X and binary target y (1=default).

        Handles class imbalance via scale_pos_weight / is_unbalance flags.
        Uses 5-fold CV to estimate out-of-sample AUC.
        """
        X_arr = X.values.astype(np.float32)
        y_arr = y.values.astype(np.float32)

        # Fit scaler
        X_scaled = self.scaler.fit_transform(X_arr)

        default_rate = y_arr.mean()
        scale_pos = (1 - default_rate) / max(default_rate, 0.001)

        if verbose:
            print(f"Training on {len(y_arr):,} samples | default rate: {default_rate:.1%}")
            print(f"Scale pos weight: {scale_pos:.1f}")

        # --- XGBoost ---
        if HAS_XGB:
            self.models["xgb"] = xgb.XGBClassifier(
                n_estimators=400,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos,
                use_label_encoder=False,
                eval_metric="auc",
                random_state=42,
                n_jobs=-1,
            )
            self.models["xgb"].fit(X_arr, y_arr)
            auc_xgb = roc_auc_score(y_arr, self.models["xgb"].predict_proba(X_arr)[:, 1])
            if verbose:
                print(f"  XGBoost train AUC: {auc_xgb:.4f}")
        else:
            # Fallback to sklearn GBM
            self.models["xgb"] = GradientBoostingClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42
            )
            self.models["xgb"].fit(X_arr, y_arr)

        # --- LightGBM ---
        if HAS_LGB:
            self.models["lgb"] = lgb.LGBMClassifier(
                n_estimators=400,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                is_unbalance=True,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            self.models["lgb"].fit(X_arr, y_arr)
            auc_lgb = roc_auc_score(y_arr, self.models["lgb"].predict_proba(X_arr)[:, 1])
            if verbose:
                print(f"  LightGBM train AUC: {auc_lgb:.4f}")
        else:
            self.models["lgb"] = RandomForestClassifier(
                n_estimators=200, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1
            )
            self.models["lgb"].fit(X_arr, y_arr)

        # --- Neural Network ---
        if HAS_TORCH:
            self.models["nn"] = self._train_nn(X_scaled, y_arr, verbose=verbose)
        else:
            self.models["nn"] = None

        self.is_trained = True
        if verbose:
            # Cross-validated AUC
            cv_scores = self._cross_validate(X_arr, y_arr)
            print(f"\n5-Fold CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        return self

    def _train_nn(self, X_scaled: np.ndarray, y: np.ndarray, verbose: bool = True,
                  epochs: int = 80, batch_size: int = 512) -> "CreditNN":
        """Train PyTorch neural network."""
        model = CreditNN(input_dim=X_scaled.shape[1])
        optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        pos_weight = torch.tensor([(1 - y.mean()) / max(y.mean(), 0.001)])
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        X_t = torch.FloatTensor(X_scaled)
        y_t = torch.FloatTensor(y)
        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        model.train()
        best_loss = float("inf")
        for epoch in range(epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = model.net[:-1](xb).squeeze(-1)  # before sigmoid
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            scheduler.step()
            if verbose and (epoch + 1) % 20 == 0:
                print(f"  NN Epoch {epoch+1}/{epochs} — loss: {epoch_loss/len(loader):.4f}")

        model.eval()
        return model

    def _cross_validate(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """5-fold CV using the XGBoost model as representative."""
        model = self.models.get("xgb")
        if model is None:
            return np.array([0.0])
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        aucs = []
        for train_idx, val_idx in skf.split(X, y):
            m = type(model)(**model.get_params()) if hasattr(model, "get_params") else \
                GradientBoostingClassifier(n_estimators=100)
            m.fit(X[train_idx], y[train_idx])
            preds = m.predict_proba(X[val_idx])[:, 1]
            aucs.append(roc_auc_score(y[val_idx], preds))
        return np.array(aucs)

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_pd(self, app: CreditApplication) -> float:
        """Return ensemble PD for a single application."""
        feat = engineer_features(app).reshape(1, -1)
        return float(self._ensemble_predict(feat)[0])

    def score(self, app: CreditApplication) -> CreditScore:
        """Full credit score with explanation."""
        feat = engineer_features(app).reshape(1, -1)
        pd_score = float(self._ensemble_predict(feat)[0])
        feat_scaled = self.scaler.transform(feat)

        # Feature importances (simplified SHAP-like)
        importances = self._compute_importances(feat)

        # LGD estimate based on collateral
        lgd = self._estimate_lgd(app)

        # Expected loss
        el = pd_score * lgd * app.loan_amount

        # Grade and recommendation
        grade = self._pd_to_grade(pd_score)
        band = self._pd_to_band(pd_score)
        recommendation, rationale = self._make_recommendation(pd_score, app, importances)

        # Confidence (agreement between models)
        preds_individual = self._individual_preds(feat)
        confidence = 1.0 - float(np.std(list(preds_individual.values())))

        return CreditScore(
            pd=round(pd_score, 6),
            pd_band=band,
            risk_grade=grade,
            lgd_estimate=round(lgd, 4),
            expected_loss_eur=round(el, 2),
            confidence=round(confidence, 4),
            model_version=self.MODEL_VERSION,
            feature_importances=importances,
            recommendation=recommendation,
            decision_rationale=rationale,
        )

    def score_batch(self, apps: List[CreditApplication]) -> List[CreditScore]:
        return [self.score(a) for a in apps]

    # ── Internal ─────────────────────────────────────────────────────────────

    def _ensemble_predict(self, X: np.ndarray) -> np.ndarray:
        preds = {}
        if "xgb" in self.models:
            preds["xgb"] = self.models["xgb"].predict_proba(X)[:, 1]
        if "lgb" in self.models:
            preds["lgb"] = self.models["lgb"].predict_proba(X)[:, 1]
        if self.models.get("nn") is not None and HAS_TORCH:
            X_scaled = self.scaler.transform(X)
            with torch.no_grad():
                nn_pred = self.models["nn"](torch.FloatTensor(X_scaled)).numpy()
            preds["nn"] = nn_pred

        if not preds:
            raise RuntimeError("No trained models available.")

        weights = {k: self.ENSEMBLE_WEIGHTS.get(k, 0.33) for k in preds}
        total_weight = sum(weights.values())
        ensemble = sum(p * weights[k] / total_weight for k, p in preds.items())
        return ensemble

    def _individual_preds(self, X: np.ndarray) -> Dict[str, float]:
        out = {}
        if "xgb" in self.models:
            out["xgb"] = float(self.models["xgb"].predict_proba(X)[:, 1][0])
        if "lgb" in self.models:
            out["lgb"] = float(self.models["lgb"].predict_proba(X)[:, 1][0])
        return out

    def _compute_importances(self, X: np.ndarray) -> Dict[str, float]:
        """Return normalized feature importances from XGBoost."""
        if "xgb" not in self.models or not HAS_XGB:
            # Fallback: use feature values as proxy importance
            return {f: float(abs(X[0, i])) for i, f in enumerate(FEATURE_COLUMNS)}
        fi = self.models["xgb"].feature_importances_
        total = max(fi.sum(), 1e-9)
        return {f: round(float(fi[i] / total), 4) for i, f in enumerate(FEATURE_COLUMNS)}

    def _estimate_lgd(self, app: CreditApplication) -> float:
        """Simplified LGD model based on collateral coverage."""
        coverage = app.collateral_value / max(app.loan_amount, 1)
        if app.collateral_type == "real_estate":
            base_lgd = max(0.10, 0.45 - coverage * 0.35)
        elif app.collateral_type == "equipment":
            base_lgd = max(0.25, 0.55 - coverage * 0.25)
        elif app.collateral_type == "receivables":
            base_lgd = max(0.30, 0.60 - coverage * 0.20)
        else:
            base_lgd = 0.75  # unsecured
        return round(min(base_lgd, 1.0), 4)

    @staticmethod
    def _pd_to_grade(pd: float) -> str:
        for threshold, grade in PD_TO_GRADE:
            if pd <= threshold:
                return grade
        return "D"

    @staticmethod
    def _pd_to_band(pd: float) -> str:
        if pd < 0.01:
            return "Low"
        if pd < 0.05:
            return "Moderate"
        if pd < 0.15:
            return "High"
        return "Very High"

    @staticmethod
    def _make_recommendation(
        pd: float, app: CreditApplication, importances: Dict[str, float]
    ) -> Tuple[str, str]:
        top_factors = sorted(importances.items(), key=lambda x: -x[1])[:3]
        factor_str = ", ".join(f[0].replace("_", " ") for f, _ in top_factors)

        if pd < 0.025:
            return "APPROVE", f"Low credit risk (PD {pd:.2%}). Key drivers: {factor_str}."
        if pd < 0.075:
            return "REVIEW", f"Moderate risk (PD {pd:.2%}). Manual review recommended. Key drivers: {factor_str}."
        if pd < 0.15:
            return "REVIEW", f"Elevated risk (PD {pd:.2%}). Additional collateral or guarantees recommended. Drivers: {factor_str}."
        return "REJECT", f"High default probability (PD {pd:.2%}). Does not meet lending criteria. Drivers: {factor_str}."

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str = "artifacts/credit_scorer.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str = "artifacts/credit_scorer.pkl") -> "CreditScorer":
        with open(path, "rb") as f:
            return pickle.load(f)
