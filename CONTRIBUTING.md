# Contributing

Thanks for your interest! This repository is a portfolio-quality reference implementation.

## Development setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the full pipeline
```bash
bash run_pipeline.sh
python -m src.explain_model
python -m src.stability
streamlit run app/app.py
```

## Style & quality
- Prefer small, testable functions
- Avoid data leakage (fit transforms on train only)
- Keep outputs in `outputs/` and avoid committing large artifacts
