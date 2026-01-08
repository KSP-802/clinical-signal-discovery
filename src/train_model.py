"""
Model training entrypoint.

Trains:
- Logistic Regression (baseline)
- Random Forest
- Gradient boosting (XGBoost if available; otherwise sklearn GradientBoosting)

Outputs:
- outputs/reports/metrics.json
- outputs/reports/MODEL_CARD.md
- outputs/reports/feature_names.json
- outputs/reports/predictions_holdout.csv
- outputs/reports/best_model.joblib
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score, f1_score,
    precision_score, recall_score, brier_score_loss
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
import joblib

from src.data_processing import load_raw, basic_qc, DataPaths
from src.feature_engineering import FeatureSpec, build_preprocessor, split_xy


def _try_xgboost():
    try:
        from xgboost import XGBClassifier  # type: ignore
        return XGBClassifier
    except Exception:
        return None


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    test_size: float = 0.2
    cv_folds: int = 5


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def build_models(seed: int) -> Dict[str, Any]:
    XGB = _try_xgboost()
    models: Dict[str, Any] = {
        "logistic_regression": LogisticRegression(max_iter=2000, solver="lbfgs"),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            random_state=seed,
            class_weight="balanced_subsample",
            n_jobs=-1,
        ),
    }

    if XGB is not None:
        models["xgboost"] = XGB(
            n_estimators=600,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=seed,
            eval_metric="logloss",
            n_jobs=-1,
        )
    else:
        models["gradient_boosting"] = GradientBoostingClassifier(random_state=seed)

    return models


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    paths = DataPaths(project_root)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw(project_root)
    qc_warnings = basic_qc(df, target_col="response")

    spec = FeatureSpec(target_col="response")
    X_df, y = split_xy(df, spec)

    cfg = TrainConfig()
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y, test_size=cfg.test_size, random_state=cfg.seed, stratify=y
    )

    # Fit preprocessor on train only (avoid leakage)
    train_with_target = pd.concat([X_train.reset_index(drop=True), pd.Series(y_train, name=spec.target_col)], axis=1)
    preprocessor = build_preprocessor(train_with_target, spec)

    models = build_models(seed=cfg.seed)
    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed)

    results: Dict[str, Any] = {
        "dataset": {"n": int(len(df)), "positive_rate": float(np.mean(y)), "qc_warnings": qc_warnings},
        "models": {},
        "best_model": None,
    }

    best_name: Optional[str] = None
    best_score = -1.0
    best_pipe: Optional[Pipeline] = None
    best_holdout_prob: Optional[np.ndarray] = None

    for name, model in models.items():
        pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])

        y_oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        oof_metrics = compute_metrics(y_train, y_oof)

        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test, y_prob)

        results["models"][name] = {"oof": oof_metrics, "test": test_metrics}

        if oof_metrics["roc_auc"] > best_score:
            best_score = oof_metrics["roc_auc"]
            best_name = name
            best_pipe = pipe
            best_holdout_prob = y_prob

    assert best_name is not None and best_pipe is not None and best_holdout_prob is not None

    results["best_model"] = {"name": best_name, "oof_roc_auc": float(best_score)}
    (paths.reports_dir / "metrics.json").write_text(json.dumps(results, indent=2))

    # Feature names
    feat_names = []
    try:
        feat_names = best_pipe.named_steps["preprocess"].get_feature_names_out().tolist()
    except Exception:
        pass
    (paths.reports_dir / "feature_names.json").write_text(json.dumps(feat_names, indent=2))

    # Holdout predictions
    preds = pd.DataFrame({
        "patient_id": X_test["patient_id"].values if "patient_id" in X_test.columns else np.arange(len(X_test)),
        "y_true": y_test,
        "y_prob": best_holdout_prob,
        "y_pred": (best_holdout_prob >= 0.5).astype(int),
    })
    preds.to_csv(paths.reports_dir / "predictions_holdout.csv", index=False)

    # Save model
    joblib.dump(best_pipe, paths.reports_dir / "best_model.joblib")

    # Model card
    model_card = f"""# Model Card (v1)

## Intended Use
Predict binary treatment response from baseline clinical features and high-dimensional biomarker measurements.
This is a synthetic dataset intended for demonstrating scientific ML workflows and interpretability.

## Data
- Source: synthetic generator (`scripts/generate_mock_data.py`)
- Target: `response` (1=Responder, 0=Non-Responder)
- Notes: includes correlation structure, missingness, and simulated batch effects.

## Modeling
Models compared:
- Logistic Regression (baseline)
- Random Forest
- {best_name}

Selection:
- Primary selection metric: ROC AUC via cross-validation on the training set.

## Performance Summary (Holdout)
Best model: **{best_name}** (OOF ROC AUC: **{best_score:.3f}**)

See `outputs/reports/metrics.json` for full metrics:
- ROC AUC, PR AUC
- Accuracy, Precision/Recall, F1
- Calibration via Brier score

## Limitations
- Synthetic data; not suitable for clinical decision-making
- Baseline-only snapshot (no time-to-event or longitudinal modeling in v1)
- Batch effects are simulated; real studies require stronger controls
"""
    (paths.reports_dir / "MODEL_CARD.md").write_text(model_card)


if __name__ == "__main__":
    main()
