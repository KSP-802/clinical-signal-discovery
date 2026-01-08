"""
Data loading and basic cleaning utilities.

Design goals:
- Keep raw vs processed separation
- Make it easy to swap in real clinical/biomarker datasets later
- Avoid leaking target information during preprocessing
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import pandas as pd


@dataclass(frozen=True)
class DataPaths:
    project_root: Path

    @property
    def raw_csv(self) -> Path:
        return self.project_root / "data" / "raw" / "mock_clinical_biomarker_data.csv"

    @property
    def processed_csv(self) -> Path:
        return self.project_root / "data" / "processed" / "model_ready_data.csv"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "outputs" / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.project_root / "outputs" / "figures"


def load_raw(project_root: Path) -> pd.DataFrame:
    """Load raw patient-level dataset."""
    paths = DataPaths(project_root)
    return pd.read_csv(paths.raw_csv)


def basic_qc(df: pd.DataFrame, target_col: str = "response") -> List[str]:
    """Basic dataset checks. Returns a list of QC warnings (empty if none)."""
    warnings: List[str] = []

    if df.empty:
        warnings.append("Dataset is empty.")
        return warnings

    required_cols = {"patient_id", target_col}
    missing = required_cols - set(df.columns)
    if missing:
        warnings.append(f"Missing required columns: {sorted(missing)}")

    if "patient_id" in df.columns and df["patient_id"].duplicated().any():
        warnings.append("Duplicate patient_id values detected. Consider de-duplication rules.")

    if target_col in df.columns:
        vals = set(df[target_col].dropna().unique().tolist())
        if not vals.issubset({0, 1}):
            warnings.append(f"Target column '{target_col}' has non-binary values: {sorted(vals)}")

    miss_rate = df.isna().mean()
    high_miss = miss_rate[miss_rate > 0.2]
    if len(high_miss) > 0:
        warnings.append(
            "High missingness (>20%) columns: "
            + ", ".join([f"{c} ({high_miss[c]*100:.1f}%)" for c in high_miss.index])
        )

    return warnings
