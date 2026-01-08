# Data Dictionary

This project uses a synthetic dataset designed to resemble early-phase clinical biomarker studies where the goal is to predict and interpret treatment response.

## Columns
- **patient_id**: Unique patient identifier.
- **age**: Age in years at baseline.
- **sex**: Biological sex at baseline (F/M).
- **baseline_severity**: Baseline disease severity score (higher = worse).
- **baseline_crp_mg_L**: Baseline C-reactive protein (mg/L), inflammatory marker.
- **prior_lines**: Number of prior systemic therapy lines.
- **treatment_arm**: Treatment assignment (A/B).
- **batch_id**: Lab batch identifier (simulated). Useful for batch effect diagnostics.
- **response**: Binary treatment response (1=Responder, 0=Non-Responder).
- **marker_001..marker_050**: Simulated biomarker features (omics-like continuous markers).

## Notes
- Biomarkers include correlation structure and simulated batch effects.
- A small amount of missingness is injected to mimic real-world data collection.
- The generative process includes nonlinear biomarker effects and a treatment–biomarker interaction.
