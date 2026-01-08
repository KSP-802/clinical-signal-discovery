# Explainable Clinical Signal Discovery Platform

Interpretable machine learning for identifying **robust drivers of treatment response** from high-dimensional clinical + biomarker data.

This repo is built to look and feel like a discovery-oriented ML workflow:
- **Prediction** (baseline + nonlinear models)
- **Interpretability** (global + local SHAP)
- **Signal robustness** (cross-validation stability)
- **Interaction exploration** (treatment–biomarker patterns)
- **Data QC** (batch effects / assay drift diagnostics)
- **Scientist-friendly UI** (Streamlit review app)

> **Important:** This is a portfolio project using synthetic data. It is not intended for clinical decision-making.

---

## What you can show in interviews
- How you prevent **data leakage** (train-only preprocessing)
- How you compare models and select based on **out-of-fold performance**
- How you produce **explainability artifacts** scientists can interpret
- How you test whether signals are **stable** vs fold-specific noise
- How you diagnose **batch effects** that can confound biological conclusions
- How you package results into a **review UI** for cross-functional stakeholders

---

## Quick start

### 1) Install dependencies
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Run the full pipeline (recommended)
```bash
make all
```
or:
```bash
bash run_pipeline.sh
python -m src.explain_model
python -m src.stability
```

### 3) Launch the Streamlit app
```bash
streamlit run app/app.py
```

---

## Key commands (explicit)
```bash
python scripts/generate_mock_data.py
python -m src.train_model
python -m src.explain_model
python -m src.stability
python -m src.evaluate_model
```

---

## Outputs
**Reports**
- `outputs/reports/metrics.json`
- `outputs/reports/MODEL_CARD.md`
- `outputs/reports/predictions_holdout.csv`
- `outputs/reports/feature_stability.csv`
- `outputs/reports/feature_stability_summary.json`
- `outputs/reports/SHAP_SUMMARY.md`

**Figures**
- `outputs/figures/roc_curve.png`
- `outputs/figures/pr_curve.png`
- `outputs/figures/calibration.png`
- `outputs/figures/shap_global_bar.png`
- `outputs/figures/shap_beeswarm.png`
- `outputs/figures/shap_waterfall_patient.png`

**SHAP Data**
- `outputs/shap_values/shap_global_importance.csv`
- `outputs/shap_values/shap_values.csv`

---

## Demo assets for GitHub
Generate static figures and a README-ready snippet:

```bash
python scripts/make_demo_assets.py
```

This writes:
- `docs/images/*.png`
- `docs/README_SNIPPET.md`

See `docs/DEMO_GUIDE.md` for optional UI recording tips.

---

## Clinical/biomedical realism baked into the synthetic data
The generator simulates common characteristics of early clinical biomarker work:
- confounding (baseline severity influences select markers)
- missingness in select labs/markers
- batch effects (assay drift)
- nonlinear biomarker effects and a treatment–marker interaction

---

## Repository layout
- `data/`: raw + processed datasets
- `scripts/`: dataset generator + demo tooling
- `src/`: feature engineering, training, explainability, stability, evaluation
- `app/`: Streamlit app (signal review UI)
- `outputs/`: metrics, figures, and reports
- `docs/`: demo assets and guidance

---

## Notes on extensibility
This project is designed to be swapped from synthetic → real data with minimal changes:
- replace the generator + loader
- map clinical fields to the FeatureSpec
- add longitudinal / time-to-event modules (future extension)

---

## License
MIT (see `LICENSE`).
