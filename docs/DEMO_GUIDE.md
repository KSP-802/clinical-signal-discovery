# Demo Guide

## Option A: Generate static artifacts (recommended)
```bash
python scripts/make_demo_assets.py
```
This will:
- run data/train/eval + SHAP + stability
- copy key figures into `docs/images/`
- generate `docs/README_SNIPPET.md`

## Option B: Record a short UI demo
1. Run:
```bash
bash run_pipeline.sh
python -m src.explain_model
python -m src.stability
streamlit run app/app.py
```
2. Use any screen recorder to capture:
- Overview tab: prediction + local SHAP table + global signals
- Signal stability tab: fold overlap + top stable features
- Treatment–biomarker interactions tab: stratified plots
- Batch diagnostics tab: batch plots and response rate by batch

Suggested length: 30–60 seconds.
