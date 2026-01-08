import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Clinical Signal Review", layout="wide")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
SHAP_DIR = PROJECT_ROOT / "outputs" / "shap_values"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
DATA_RAW = PROJECT_ROOT / "data" / "raw" / "mock_clinical_biomarker_data.csv"


@st.cache_data
def load_raw_df() -> pd.DataFrame:
    return pd.read_csv(DATA_RAW)


@st.cache_resource
def load_model():
    model_path = REPORTS_DIR / "best_model.joblib"
    if not model_path.exists():
        return None
    return joblib.load(model_path)


@st.cache_data
def load_metrics() -> dict | None:
    p = REPORTS_DIR / "metrics.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


@st.cache_data
def load_stability() -> tuple[pd.DataFrame | None, dict | None]:
    csvp = REPORTS_DIR / "feature_stability.csv"
    sump = REPORTS_DIR / "feature_stability_summary.json"
    if not csvp.exists() or not sump.exists():
        return None, None
    return pd.read_csv(csvp), json.loads(sump.read_text())


@st.cache_data
def load_shap_global() -> pd.DataFrame | None:
    p = SHAP_DIR / "shap_global_importance.csv"
    if not p.exists():
        return None
    return pd.read_csv(p)


@st.cache_data
def load_shap_values() -> pd.DataFrame | None:
    p = SHAP_DIR / "shap_values.csv"
    if not p.exists():
        return None
    return pd.read_csv(p)


def _list_marker_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("marker_")]


def _boxplot_by_group(df: pd.DataFrame, value_col: str, group_col: str, title: str):
    groups = [g for g in df[group_col].dropna().unique().tolist()]
    data = [df.loc[df[group_col] == g, value_col].dropna().values for g in groups]
    plt.figure()
    plt.boxplot(data, labels=[str(g) for g in groups], showfliers=False)
    plt.title(title)
    plt.xlabel(group_col)
    plt.ylabel(value_col)
    st.pyplot(plt.gcf(), clear_figure=True)


def main():
    st.title("Explainable Clinical Signal Review")
    st.caption("Prediction + interpretability + stability views for clinical + biomarker datasets.")

    st.sidebar.header("Run status")
    model = load_model()
    metrics = load_metrics()
    if model is None:
        st.sidebar.error("Model not found. Run: python -m src.train_model")
    else:
        st.sidebar.success("Model loaded")

    shap_global = load_shap_global()
    shap_values = load_shap_values()
    if shap_global is None or shap_values is None:
        st.sidebar.warning("SHAP outputs not found. Run: python -m src.explain_model")
    else:
        st.sidebar.success("SHAP outputs loaded")

    stab_df, stab_summary = load_stability()
    if stab_df is None or stab_summary is None:
        st.sidebar.warning("Stability outputs not found. Run: python -m src.stability")
    else:
        st.sidebar.success("Stability outputs loaded")

    st.sidebar.divider()
    st.sidebar.header("Data")
    use_uploaded = st.sidebar.checkbox("Upload my own CSV", value=False)

    if use_uploaded:
        up = st.sidebar.file_uploader("Upload patient-level CSV", type=["csv"])
        if up is None:
            st.info("Upload a CSV to begin, or uncheck to use the bundled synthetic dataset.")
            return
        df = pd.read_csv(up)
    else:
        df = load_raw_df()

    expected_cols = {"patient_id", "response", "treatment_arm", "batch_id"}
    missing = expected_cols - set(df.columns)
    if missing:
        st.error(f"Dataset missing required columns: {sorted(list(missing))}")
        return

    marker_cols = _list_marker_cols(df)

    # Sidebar selectors for interaction/QC tabs
    st.sidebar.header("Views")
    pid = st.sidebar.selectbox("Select patient_id", options=df["patient_id"].astype(str).tolist(), index=0)
    selected_marker = st.sidebar.selectbox("Select biomarker (for plots)", options=marker_cols, index=0)

    tabs = st.tabs(["Overview", "Signal stability", "Treatment–biomarker interactions", "Batch effect diagnostics"])

    # ---------------- Overview ----------------
    with tabs[0]:
        colA, colB = st.columns([1, 1])

        row = df.loc[df["patient_id"].astype(str) == str(pid)].iloc[0:1]

        with colA:
            st.subheader("Patient snapshot")
            st.dataframe(row.T, use_container_width=True)

            st.subheader("Predicted response probability")
            if model is None:
                st.warning("Train a model to see predictions.")
            else:
                X = row.drop(columns=["response"])
                try:
                    prob = float(model.predict_proba(X)[:, 1][0])
                    st.metric("P(Response=1)", f"{prob:.3f}")
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

            st.subheader("Local explanation (from SHAP sample)")
            if shap_values is None:
                st.info("Run SHAP generation to populate local explanation table.")
            else:
                sv = shap_values.loc[shap_values["patient_id"].astype(str) == str(pid)] if "patient_id" in shap_values.columns else pd.DataFrame()
                if sv.empty:
                    st.info("This patient was not included in the SHAP sample. Re-run with larger sample_size in src/explain_model.py.")
                else:
                    sv_row = sv.iloc[0]
                    drop_cols = {"patient_id", "y_true"}
                    feat_cols = [c for c in shap_values.columns if c not in drop_cols]
                    contrib = pd.DataFrame({"feature": feat_cols, "shap_value": sv_row[feat_cols].values})
                    contrib["abs"] = contrib["shap_value"].abs()
                    contrib = contrib.sort_values("abs", ascending=False).drop(columns=["abs"]).head(20)
                    st.dataframe(contrib, use_container_width=True)

        with colB:
            st.subheader("Model performance summary")
            if metrics is None:
                st.info("Run training to generate metrics.json")
            else:
                best = metrics.get("best_model", {})
                st.write({"best_model": best})
                # show a compact table for test metrics
                models = metrics.get("models", {})
                rows = []
                for k, v in models.items():
                    t = v.get("test", {})
                    rows.append({"model": k, **t})
                if rows:
                    st.dataframe(pd.DataFrame(rows).sort_values("roc_auc", ascending=False), use_container_width=True)

            st.subheader("Global signals (SHAP)")
            if shap_global is None:
                st.info("Run SHAP generation to populate global importance.")
            else:
                st.dataframe(shap_global.head(25), use_container_width=True)

            st.subheader("Key figures")
            figs = [
                ("SHAP Global Bar", FIG_DIR / "shap_global_bar.png"),
                ("SHAP Beeswarm", FIG_DIR / "shap_beeswarm.png"),
                ("SHAP Waterfall (example patient)", FIG_DIR / "shap_waterfall_patient.png"),
                ("ROC Curve", FIG_DIR / "roc_curve.png"),
                ("PR Curve", FIG_DIR / "pr_curve.png"),
                ("Calibration", FIG_DIR / "calibration.png"),
            ]
            for title, p in figs:
                st.markdown(f"**{title}**")
                if p.exists():
                    st.image(str(p), use_container_width=True)
                else:
                    st.caption("Not generated yet.")

    # ---------------- Signal stability ----------------
    with tabs[1]:
        st.subheader("Signal stability across cross-validation folds")
        st.caption("Helps distinguish robust signals from fold-specific noise.")

        if stab_df is None or stab_summary is None:
            st.info("Run: python -m src.stability")
        else:
            st.write({
                "cv_folds": stab_summary.get("cv_folds"),
                "top_k": stab_summary.get("top_k"),
                "mean_pairwise_jaccard_topk": stab_summary.get("mean_pairwise_jaccard_topk"),
            })

            in_all = stab_summary.get("features_in_all_folds_topk", [])
            st.markdown("**Features appearing in Top-K across all folds**")
            st.write(in_all if in_all else "None (increase sample size / tune model / review top_k)")

            # Frequency table
            freq = pd.DataFrame(stab_summary.get("top_features_by_frequency", []))
            if not freq.empty:
                st.markdown("**Top features by fold frequency (Top-K membership)**")
                st.dataframe(freq, use_container_width=True)

            # Mean importance across folds
            mean_imp = stab_df.groupby("feature", as_index=False)["importance"].mean().sort_values("importance", ascending=False).head(30)
            st.markdown("**Mean normalized importance across folds (Top 30)**")
            st.dataframe(mean_imp, use_container_width=True)

            # Plot (top 20)
            top = mean_imp.head(20).iloc[::-1]
            plt.figure()
            plt.barh(top["feature"], top["importance"])
            plt.xlabel("Mean normalized importance")
            plt.title("Stability: Mean Importance (Top 20)")
            st.pyplot(plt.gcf(), clear_figure=True)

    # ---------------- Treatment–biomarker interactions ----------------
    with tabs[2]:
        st.subheader("Treatment–biomarker interactions")
        st.caption("Explores whether biomarker distributions and response differ by treatment arm (hypothesis generation).")

        # Basic stratified summaries
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**Response rate by treatment arm**")
            summary = (
                df.groupby("treatment_arm")["response"]
                .agg(["count", "mean"])
                .rename(columns={"mean": "response_rate"})
                .reset_index()
            )
            st.dataframe(summary, use_container_width=True)

        with c2:
            st.markdown(f"**Biomarker distribution by arm: {selected_marker}**")
            _boxplot_by_group(df, selected_marker, "treatment_arm", f"{selected_marker} by treatment_arm")

        st.markdown(f"**Biomarker distribution by response and arm: {selected_marker}**")
        # Create combined group label
        df_tmp = df.copy()
        df_tmp["arm_response"] = df_tmp["treatment_arm"].astype(str) + "_R" + df_tmp["response"].astype(int).astype(str)
        _boxplot_by_group(df_tmp, selected_marker, "arm_response", f"{selected_marker} by arm + response")

        st.markdown("**Model-predicted probability vs biomarker (by arm)**")
        if model is None:
            st.info("Train a model to see predicted probabilities.")
        else:
            X_all = df.drop(columns=["response"])
            try:
                p_all = model.predict_proba(X_all)[:, 1]
                plot_df = df[[selected_marker, "treatment_arm"]].copy()
                plot_df["p_response"] = p_all
                plt.figure()
                for arm in sorted(plot_df["treatment_arm"].unique().tolist()):
                    sub = plot_df.loc[plot_df["treatment_arm"] == arm]
                    plt.scatter(sub[selected_marker], sub["p_response"], s=10, alpha=0.5, label=f"Arm {arm}")
                plt.xlabel(selected_marker)
                plt.ylabel("Predicted P(Response=1)")
                plt.title("Predicted probability vs biomarker (colored by treatment arm)")
                plt.legend()
                st.pyplot(plt.gcf(), clear_figure=True)
            except Exception as e:
                st.error(f"Could not generate prediction scatter: {e}")

    # ---------------- Batch effect diagnostics ----------------
    with tabs[3]:
        st.subheader("Batch effect diagnostics")
        st.caption("Quick checks for assay drift / batch-related shifts that can confound biological signal.")

        st.markdown(f"**{selected_marker} by batch_id**")
        _boxplot_by_group(df, selected_marker, "batch_id", f"{selected_marker} by batch_id")

        st.markdown("**Batch-level summary statistics**")
        batch_stats = df.groupby("batch_id")[selected_marker].agg(["count", "mean", "median", "std"]).reset_index()
        st.dataframe(batch_stats, use_container_width=True)

        st.markdown("**Response rate by batch_id**")
        resp_by_batch = df.groupby("batch_id")["response"].agg(["count", "mean"]).rename(columns={"mean": "response_rate"}).reset_index()
        st.dataframe(resp_by_batch, use_container_width=True)

    st.divider()
    st.subheader("Reproduce artifacts")
    st.code(
        """python scripts/generate_mock_data.py
python -m src.train_model
python -m src.explain_model
python -m src.stability
python -m src.evaluate_model
streamlit run app/app.py""",
        language="bash",
    )


if __name__ == "__main__":
    main()
