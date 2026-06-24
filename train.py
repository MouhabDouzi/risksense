"""
RiskSense Training Pipeline
=============================
End-to-end training: data generation → feature engineering → model training → evaluation → save.

Usage:
    python train.py [--samples 10000] [--test-size 0.2] [--output artifacts/]

Outputs:
    artifacts/credit_scorer.pkl      — Trained ensemble model
    artifacts/training_report.json   — Performance metrics
    artifacts/feature_importance.csv — Feature importance ranking
"""

import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import train_test_split

# ── Internal imports ──────────────────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from risksense.data.generate_data import generate_sme_dataset
from risksense.models.credit_scorer import CreditScorer, engineer_features_batch, FEATURE_COLUMNS
from risksense.models.capital_calculator import BaselIVCalculator


def main(n_samples: int = 10_000, test_size: float = 0.20, output_dir: str = "artifacts"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    print("=" * 60)
    print("  RiskSense — Training Pipeline")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # ── 1. Data Generation ────────────────────────────────────────────────────
    print("\n[1/5] Generating synthetic SME dataset...")
    df = generate_sme_dataset(
        n_samples=n_samples,
        output_path="data/processed/sme_credit_data.csv"
    )

    # ── 2. Feature Engineering ────────────────────────────────────────────────
    print("\n[2/5] Engineering features...")
    X = engineer_features_batch(df)
    y = df["default"]

    print(f"  Feature matrix shape: {X.shape}")
    print(f"  Features: {', '.join(FEATURE_COLUMNS[:5])}... ({len(FEATURE_COLUMNS)} total)")

    # Train / test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

    # ── 3. Model Training ─────────────────────────────────────────────────────
    print("\n[3/5] Training ensemble model...")
    scorer = CreditScorer()
    t0 = time.perf_counter()
    scorer.fit(X_train, y_train, verbose=True)
    train_time = time.perf_counter() - t0
    print(f"  Training time: {train_time:.1f}s")

    # ── 4. Evaluation ─────────────────────────────────────────────────────────
    print("\n[4/5] Evaluating on hold-out test set...")

    test_preds = scorer._ensemble_predict(X_test.values)
    test_labels_bin = (test_preds >= 0.5).astype(int)

    auc = roc_auc_score(y_test, test_preds)
    ap = average_precision_score(y_test, test_preds)

    # Gini coefficient (standard banking metric)
    gini = 2 * auc - 1

    # KS statistic
    from scipy.stats import ks_2samp
    ks_stat, ks_pval = ks_2samp(
        test_preds[y_test == 1],
        test_preds[y_test == 0]
    )

    print(f"\n  ── Test Set Metrics ──────────────────────────────")
    print(f"  ROC AUC:   {auc:.4f}  (target: >0.80 for IRB approval)")
    print(f"  Gini coef: {gini:.4f}  (target: >0.60 for banking)")
    print(f"  Avg Prec:  {ap:.4f}")
    print(f"  KS stat:   {ks_stat:.4f} (p={ks_pval:.2e})")
    print(f"\n{classification_report(y_test, test_labels_bin, target_names=['Performing', 'Default'])}")

    # ── Basel IV calibration validation ──────────────────────────────────────
    print("  ── Basel IV Validation ───────────────────────────")
    calc = BaselIVCalculator()
    sample = df.sample(100, random_state=42)
    X_sample = engineer_features_batch(sample)
    pds = scorer._ensemble_predict(X_sample.values)

    avg_pd = pds.mean()
    avg_rwa_rate = []
    for pd_i, lgd, ead in zip(pds, [0.45] * 100, sample["loan_amount"].values):
        r = calc.calculate_single("x", float(pd_i), 0.45, float(ead))
        avg_rwa_rate.append(r.rwa_effective / ead)

    print(f"  Average predicted PD: {avg_pd:.2%}")
    print(f"  Average RWA/EAD:      {np.mean(avg_rwa_rate):.2%}")
    floor_binding = sum(
        1 for pd_i, ead in zip(pds, sample["loan_amount"].values)
        if calc.calculate_single("x", float(pd_i), 0.45, float(ead)).floor_binding
    )
    print(f"  Output floor binding: {floor_binding}/100 exposures")

    # ── 5. Save ───────────────────────────────────────────────────────────────
    print(f"\n[5/5] Saving artifacts to {output_dir}/...")
    scorer.save(os.path.join(output_dir, "credit_scorer.pkl"))

    # Feature importances
    fi = scorer._compute_importances(X_test.values[:1])
    fi_df = pd.DataFrame(fi.items(), columns=["feature", "importance"]).sort_values(
        "importance", ascending=False
    )
    fi_df.to_csv(os.path.join(output_dir, "feature_importance.csv"), index=False)

    # Training report
    report = {
        "timestamp": datetime.now().isoformat(),
        "n_samples_train": int(len(X_train)),
        "n_samples_test": int(len(X_test)),
        "n_features": len(FEATURE_COLUMNS),
        "default_rate_train": float(y_train.mean()),
        "metrics": {
            "roc_auc": round(float(auc), 4),
            "gini_coefficient": round(float(gini), 4),
            "average_precision": round(float(ap), 4),
            "ks_statistic": round(float(ks_stat), 4),
        },
        "training_time_seconds": round(train_time, 1),
        "model_version": CreditScorer.MODEL_VERSION,
        "regulatory_context": {
            "framework": "Basel IV / CRR3 (EU 2024/1623)",
            "output_floor": 0.725,
            "capital_ratios": {"cet1_min": 0.045, "tier1_min": 0.06, "tc_min": 0.08},
        },
        "top_5_features": fi_df.head(5)["feature"].tolist(),
    }
    with open(os.path.join(output_dir, "training_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n  credit_scorer.pkl         ({os.path.getsize(os.path.join(output_dir, 'credit_scorer.pkl'))//1024} KB)")
    print(f"  training_report.json")
    print(f"  feature_importance.csv")

    print("\n" + "=" * 60)
    print(f"  Training complete — AUC: {auc:.4f} | Gini: {gini:.4f}")
    print("  Run: uvicorn risksense.api.main:app --reload")
    print("=" * 60)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RiskSense credit model")
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--output", type=str, default="artifacts")
    args = parser.parse_args()
    main(n_samples=args.samples, test_size=args.test_size, output_dir=args.output)

