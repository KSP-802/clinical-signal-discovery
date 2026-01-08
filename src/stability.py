"""
Feature stability analysis across CV folds.

Goal:
- Provide a practical "signal stability" view: which features consistently rank as important
- Output a fold-by-feature importance table for UI consumption

Creates:
- outputs/reports/feature_stability.csv
- outputs/reports/feature_stability_summary.json

Notes:
- Uses model type-specific importances:
  - tree-based: feature_importances_
  - linear: abs(coef_)
- Runs on the same raw dataset and preprocessing strategy as training.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
import joblib

from src.data_processing import load_raw, DataPaths
from src.feature_engineering import FeatureSpec, build_preprocessor, split_xy


@dataclass(frozen=True)
class StabilityConfig:
    seed: int = 42
    cv_folds: int = 5
    top_k: int = 25


def _importance_from_model(model) -> Optional[np.ndarray]:
    # Tree models (sklearn + xgboost)
    if hasattr(model, "feature_importances_"):
        imp = getattr(model, "feature_importances_")
        return np.asarray(imp, dtype=float)

    # Linear models
    if hasattr(model, "coef_"):
        coef = getattr(model, "coef_")
        arr = np.asarray(coef, dtype=float)
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr[0]
        return np.abs(arr)

    return None


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    paths = DataPaths(project_root)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    model_path = paths.reports_dir / "best_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Missing best_model.joblib. Run: python -m src.train_model")

    best_pipe: Pipeline = joblib.load(model_path)
    best_model = best_pipe.named_steps["model"].__class__  # use same estimator class for fold refits

    df = load_raw(project_root)
    spec = FeatureSpec(target_col="response")
    X_df, y = split_xy(df, spec)

    cfg = StabilityConfig()
    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed)

    rows: List[Dict[str, Any]] = []
    top_features_by_fold: List[List[str]] = []

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X_df, y), start=1):
        X_tr, y_tr = X_df.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X_df.iloc[va_idx], y[va_idx]

        # Fit preprocessing on training fold only
        train_with_target = pd.concat([X_tr.reset_index(drop=True), pd.Series(y_tr, name=spec.target_col)], axis=1)
        preprocessor = build_preprocessor(train_with_target, spec)

        # Re-instantiate model with same params if possible
        model_instance = best_pipe.named_steps["model"]
        try:
            # clone-like by using get_params
            params = model_instance.get_params()
            model = model_instance.__class__(**params)
        except Exception:
            model = model_instance.__class__()

        pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
        pipe.fit(X_tr, y_tr)

        # Feature names
        try:
            feature_names = pipe.named_steps["preprocess"].get_feature_names_out().tolist()
        except Exception:
            feature_names = [f"f_{i}" for i in range(pipe.named_steps["preprocess"].transform(X_va.iloc[:1]).shape[1])]

        imp = _importance_from_model(pipe.named_steps["model"])
        if imp is None:
            # Fallback: no direct importances; skip fold
            continue

        # Normalize for comparability
        if np.nanmax(imp) > 0:
            imp = imp / (np.nanmax(imp) + 1e-12)

        fold_imp = pd.DataFrame({"feature": feature_names, "importance": imp})
        fold_imp = fold_imp.sort_values("importance", ascending=False)

        top_feats = fold_imp.head(cfg.top_k)["feature"].tolist()
        top_features_by_fold.append(top_feats)

        for _, r in fold_imp.iterrows():
            rows.append({"fold": fold, "feature": r["feature"], "importance": float(r["importance"])})

    out = pd.DataFrame(rows)
    out_path = paths.reports_dir / "feature_stability.csv"
    out.to_csv(out_path, index=False)

    # Summary: overlap and counts
    counts: Dict[str, int] = {}
    for feats in top_features_by_fold:
        for f in feats:
            counts[f] = counts.get(f, 0) + 1

    # Jaccard overlap between folds (top_k sets)
    jacc = []
    for i in range(len(top_features_by_fold)):
        for j in range(i + 1, len(top_features_by_fold)):
            a, b = set(top_features_by_fold[i]), set(top_features_by_fold[j])
            if len(a | b) == 0:
                continue
            jacc.append(len(a & b) / len(a | b))

    summary = {
        "cv_folds": cfg.cv_folds,
        "top_k": cfg.top_k,
        "mean_pairwise_jaccard_topk": float(np.mean(jacc)) if jacc else None,
        "features_in_all_folds_topk": sorted([f for f, c in counts.items() if c == cfg.cv_folds]),
        "features_by_fold_topk": top_features_by_fold,
        "top_features_by_frequency": sorted(
            [{"feature": f, "fold_count": c} for f, c in counts.items()],
            key=lambda d: (-d["fold_count"], d["feature"]),
        )[:50],
    }
    (paths.reports_dir / "feature_stability_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
