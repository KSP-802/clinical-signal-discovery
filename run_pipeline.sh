#!/usr/bin/env bash
set -euo pipefail

python scripts/generate_mock_data.py
python -m src.train_model
python -m src.evaluate_model

echo "Done. See outputs/reports and outputs/figures."
