"""
Evaluation utilities: plots + summaries.

Creates:
- outputs/figures/roc_curve.png
- outputs/figures/pr_curve.png
- outputs/figures/calibration.png
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay
from sklearn.calibration import calibration_curve

from src.data_processing import DataPaths


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    paths = DataPaths(project_root)
    paths.figures_dir.mkdir(parents=True, exist_ok=True)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    preds_path = paths.reports_dir / "predictions_holdout.csv"
    if not preds_path.exists():
        raise FileNotFoundError("Run training first: python -m src.train_model")

    preds = pd.read_csv(preds_path)
    y_true = preds["y_true"].to_numpy()
    y_prob = preds["y_prob"].to_numpy()

    # ROC curve
    plt.figure()
    RocCurveDisplay.from_predictions(y_true, y_prob)
    plt.tight_layout()
    plt.savefig(paths.figures_dir / "roc_curve.png", dpi=200)
    plt.close()

    # PR curve
    plt.figure()
    PrecisionRecallDisplay.from_predictions(y_true, y_prob)
    plt.tight_layout()
    plt.savefig(paths.figures_dir / "pr_curve.png", dpi=200)
    plt.close()

    # Calibration
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
    plt.figure()
    plt.plot(mean_pred, frac_pos, marker="o")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.title("Calibration (Holdout)")
    plt.tight_layout()
    plt.savefig(paths.figures_dir / "calibration.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
