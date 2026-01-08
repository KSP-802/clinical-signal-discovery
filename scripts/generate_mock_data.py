"""
Generate a synthetic clinical + biomarker dataset for the Explainable Clinical Signal Discovery Platform.

Outputs:
- data/raw/mock_clinical_biomarker_data.csv
- data/processed/model_ready_data.csv
- data/raw/DATA_DICTIONARY.md
"""
from pathlib import Path
import numpy as np
import pandas as pd

def main(project_root: Path, n: int = 1200, m: int = 50, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)

    patient_id = [f"P{str(i).zfill(5)}" for i in range(1, n+1)]
    age = rng.integers(18, 86, size=n)
    sex = rng.choice(["F", "M"], size=n, p=[0.52, 0.48])
    baseline_severity = np.clip(rng.normal(55, 12, size=n), 20, 90)
    baseline_crp = np.clip(rng.lognormal(mean=2.0, sigma=0.55, size=n), 0.5, 80)
    prior_lines = rng.integers(0, 6, size=n)
    treatment_arm = rng.choice(["A", "B"], size=n, p=[0.5, 0.5])

    latent = rng.normal(0, 1, size=(n, 5))
    loadings = rng.normal(0, 0.7, size=(5, m))
    biomarkers = latent @ loadings + rng.normal(0, 0.7, size=(n, m))

    severity_effect_idx = [1, 7, 13, 21, 34]
    for j in severity_effect_idx:
        biomarkers[:, j] += (baseline_severity - baseline_severity.mean()) / 15.0 * rng.normal(0.8, 0.15)

    signal_idx = [2, 9, 17, 28, 41]
    interaction_idx = [5, 26]

    logit = (
        0.8
        - 0.035 * (baseline_severity - 55)
        - 0.025 * np.log1p(baseline_crp)
        - 0.15 * prior_lines
    )

    for j in signal_idx:
        logit += 0.6 * np.tanh(biomarkers[:, j])

    logit += 0.9 * (biomarkers[:, 28] > np.quantile(biomarkers[:, 28], 0.75)).astype(float)
    logit += np.where(treatment_arm == "B", 0.25, 0.0)

    for j in interaction_idx:
        logit += np.where(treatment_arm == "B", 0.55 * np.maximum(0, biomarkers[:, j]), 0.0)

    batch_id = rng.integers(1, 9, size=n)
    batch_noise = rng.normal(0, 0.25, size=(8, m))
    biomarkers += batch_noise[batch_id - 1]

    prob = 1 / (1 + np.exp(-logit))
    response = rng.binomial(1, np.clip(prob, 0.02, 0.98))

    df = pd.DataFrame({
        "patient_id": patient_id,
        "age": age,
        "sex": sex,
        "baseline_severity": np.round(baseline_severity, 2),
        "baseline_crp_mg_L": np.round(baseline_crp, 2),
        "prior_lines": prior_lines,
        "treatment_arm": treatment_arm,
        "batch_id": batch_id,
        "response": response
    })

    for k in range(m):
        df[f"marker_{str(k+1).zfill(3)}"] = np.round(biomarkers[:, k], 4)

    for col in ["baseline_crp_mg_L"] + [f"marker_{str(i).zfill(3)}" for i in [3, 10, 18, 29, 42]]:
        mask = rng.random(n) < 0.03
        df.loc[mask, col] = np.nan

    raw_dir = project_root / "data" / "raw"
    proc_dir = project_root / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(raw_dir / "mock_clinical_biomarker_data.csv", index=False)

    df_proc = df.copy()
    df_proc["sex"] = df_proc["sex"].map({"F": 0, "M": 1}).astype("float")
    df_proc["treatment_arm"] = df_proc["treatment_arm"].map({"A": 0, "B": 1}).astype("int")

    for c in df_proc.columns:
        if c != "patient_id" and df_proc[c].dtype.kind in "if":
            df_proc[c] = df_proc[c].fillna(df_proc[c].median())

    df_proc.to_csv(proc_dir / "model_ready_data.csv", index=False)

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    main(project_root)
