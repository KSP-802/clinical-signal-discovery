"""
Explainability (SHAP) module.

Creates:
- outputs/shap_values/shap_values.csv (sampled)
- outputs/figures/shap_global_bar.png
- outputs/figures/shap_beeswarm.png
- outputs/figures/shap_waterfall_patient.png
- outputs/reports/SHAP_SUMMARY.md

Notes:
- Uses the trained pipeline at outputs/reports/best_model.joblib
- Runs on a configurable sample size for speed
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

import shap  # type: ignore

from src.data_processing import DataPaths, load_raw
from src.feature_engineering import FeatureSpec, split_xy


def _pick_shap_explainer(model, X_background: np.ndarray):
    """Pick an appropriate SHAP explainer depending on model family."""
    model_name = model.__class__.__name__.lower()
    if "xgb" in model_name or "randomforest" in model_name or "gradientboost" in model_name or "gb" == model_name:
        return shap.TreeExplainer(model)
    if "logistic" in model_name or "linear" in model_name:
        # Using generic Explainer is often robust across versions
        return shap.Explainer(model, X_background)
    # Fallback
    return shap.Explainer(model, X_background)


def _ensure_dirs(paths: DataPaths) -> None:
    paths.figures_dir.mkdir(parents=True, exist_ok=True)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    (paths.project_root / "outputs" / "shap_values").mkdir(parents=True, exist_ok=True)


def main(sample_size: int = 300, background_size: int = 100, seed: int = 42) -> None:
    project_root = Path(__file__).resolve().parents[1]
    paths = DataPaths(project_root)
    _ensure_dirs(paths)

    model_path = paths.reports_dir / "best_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Missing best_model.joblib. Run: python -m src.train_model")

    pipe = joblib.load(model_path)
    preprocess = pipe.named_steps["preprocess"]
    model = pipe.named_steps["model"]

    # Load raw and build X/y (we will let pipeline handle preprocessing)
    df = load_raw(project_root)
    spec = FeatureSpec(target_col="response")
    X_df, y = split_xy(df, spec)

    # Sample rows for SHAP computation
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_df), size=min(sample_size, len(X_df)), replace=False)
    X_sample = X_df.iloc[idx].reset_index(drop=True)
    y_sample = y[idx]

    # Transform to model input space
    X_sample_t = preprocess.transform(X_sample)
    # background for kernel-based explainers / stability
    bidx = rng.choice(X_sample_t.shape[0], size=min(background_size, X_sample_t.shape[0]), replace=False)
    X_bg = X_sample_t[bidx]

    explainer = _pick_shap_explainer(model, X_bg)

    # Compute SHAP values for positive class
    # Different explainers return different shapes; normalize to (n, p)
    shap_values = explainer(X_sample_t)
    # shap_values.values can be (n, p) or (n, p, 2)
    vals = shap_values.values
    if vals.ndim == 3:
        # pick positive class index 1 if present
        vals = vals[:, :, 1]

    # Feature names
    try:
        feature_names = preprocess.get_feature_names_out().tolist()
    except Exception:
        feature_names = [f"f_{i}" for i in range(X_sample_t.shape[1])]

    # Save shap values (sampled)
    shap_df = pd.DataFrame(vals, columns=feature_names)
    shap_df.insert(0, "patient_id", X_sample["patient_id"].values if "patient_id" in X_sample.columns else np.arange(len(X_sample)))
    shap_df.insert(1, "y_true", y_sample)
    shap_df.to_csv(project_root / "outputs" / "shap_values" / "shap_values.csv", index=False)

    # Global importance (mean |SHAP|)
    mean_abs = np.abs(vals).mean(axis=0)
    imp = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(project_root / "outputs" / "shap_values" / "shap_global_importance.csv", index=False)

    # Plot: global bar (top 25)
    plt.figure()
    top = imp.head(25).iloc[::-1]
    plt.barh(top["feature"], top["mean_abs_shap"])
    plt.xlabel("Mean |SHAP value|")
    plt.title("Global Feature Importance (Top 25)")
    plt.tight_layout()
    plt.savefig(paths.figures_dir / "shap_global_bar.png", dpi=200)
    plt.close()

    # Plot: beeswarm (top 25)
    plt.figure()
    shap.summary_plot(vals, X_sample_t, feature_names=feature_names, max_display=25, show=False)
    plt.tight_layout()
    plt.savefig(paths.figures_dir / "shap_beeswarm.png", dpi=200)
    plt.close()

    # Local explanation: first sampled patient
    i = 0
    plt.figure()
    # Use waterfall plot from Explanation object when possible
    try:
        # Reconstruct a single-row Explanation with proper base_values
        base = shap_values.base_values
        if isinstance(base, np.ndarray) and base.ndim > 1:
            base_i = base[i, 1] if base.shape[1] > 1 else base[i, 0]
        elif isinstance(base, np.ndarray):
            base_i = base[i]
        else:
            base_i = base
        exp = shap.Explanation(values=vals[i], base_values=base_i, data=X_sample_t[i], feature_names=feature_names)
        shap.plots.waterfall(exp, max_display=20, show=False)
    except Exception:
        # Fallback to bar of absolute contributions
        order = np.argsort(np.abs(vals[i]))[::-1][:20][::-1]
        plt.barh([feature_names[j] for j in order], vals[i][order])
        plt.title("Local Feature Contributions (Top 20)")
        plt.xlabel("SHAP value")
    plt.tight_layout()
    plt.savefig(paths.figures_dir / "shap_waterfall_patient.png", dpi=200)
    plt.close()

    # Narrative summary
    top_features = imp.head(10)["feature"].tolist()
    summary_md = f"""# SHAP Explainability Summary

This report summarizes model interpretability outputs generated with SHAP on a sampled subset of patients.

## What was generated
- Global feature importance: `outputs/shap_values/shap_global_importance.csv`
- Sampled SHAP values: `outputs/shap_values/shap_values.csv`
- Figures:
  - `outputs/figures/shap_global_bar.png`
  - `outputs/figures/shap_beeswarm.png`
  - `outputs/figures/shap_waterfall_patient.png`

## Interpretable takeaway (Top signals)
The strongest global signals (mean |SHAP|, sampled) include:
{chr(10).join([f"- {f}" for f in top_features])}

## Notes
- SHAP values were computed on **{len(X_sample)}** sampled patients for speed.
- For rigorous studies, increase `sample_size` and evaluate stability across folds.
"""
    (paths.reports_dir / "SHAP_SUMMARY.md").write_text(summary_md)


if __name__ == "__main__":
    # Defaults are intentionally modest for fast iteration
    main()
