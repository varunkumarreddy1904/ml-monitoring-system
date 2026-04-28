"""
Streamlit Dashboard for ML Monitoring System.

4 tabs:
  1. Overview  — current model version, requests/hour, latest F1, drift status
  2. Drift     — time-series PSI per feature, K-S p-values, Evidently report
  3. Performance — rolling F1, accuracy, confusion matrix
  4. Model Registry — MLflow runs table, Production vs Staging, promote button

Usage:
    streamlit run dashboard/streamlit_app.py --server.port 8501
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

import config
from api.db import SessionLocal, InferenceLog, MonitoringMetric

# ── Page Config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Monitoring Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark theme overrides */
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #0f3460;
        margin-bottom: 10px;
    }
    .status-ok { color: #00d2ff; font-weight: bold; }
    .status-warning { color: #f9a825; font-weight: bold; }
    .status-critical { color: #ff1744; font-weight: bold; }
    .stMetric { background-color: transparent; }
    div[data-testid="stMetricValue"] { font-size: 2rem; }
</style>
""", unsafe_allow_html=True)


# ── Data Loading Helpers ─────────────────────────────────────────────────

@st.cache_data(ttl=config.DASHBOARD_REFRESH_SECONDS)
def load_inference_logs(hours: int = 168) -> pd.DataFrame:
    """Load recent inference logs from SQLite."""
    db = SessionLocal()
    try:
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        logs = db.query(InferenceLog).filter(
            InferenceLog.timestamp >= cutoff
        ).all()
        if not logs:
            return pd.DataFrame()
        data = [{
            "id": l.id,
            "timestamp": l.timestamp,
            "request_id": l.request_id,
            "prediction": l.prediction,
            "predicted_class": l.predicted_class,
            "label_actual": l.label_actual,
            "model_version": l.model_version,
        } for l in logs]
        return pd.DataFrame(data)
    finally:
        db.close()


@st.cache_data(ttl=config.DASHBOARD_REFRESH_SECONDS)
def load_metrics(hours: int = 168) -> pd.DataFrame:
    """Load monitoring metrics from SQLite."""
    db = SessionLocal()
    try:
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        metrics = db.query(MonitoringMetric).filter(
            MonitoringMetric.timestamp >= cutoff
        ).all()
        if not metrics:
            return pd.DataFrame()
        data = [{
            "id": m.id,
            "timestamp": m.timestamp,
            "metric_name": m.metric_name,
            "feature_name": m.feature_name,
            "value": m.value,
            "status": m.status,
            "model_version": m.model_version,
        } for m in metrics]
        return pd.DataFrame(data)
    finally:
        db.close()


def get_status_color(status: str) -> str:
    """Return CSS class for status badge."""
    return {
        "ok": "#00d2ff",
        "warning": "#f9a825",
        "critical": "#ff1744",
    }.get(status, "#999")


def status_indicator(status: str) -> str:
    """Return a colored circle indicator."""
    color = get_status_color(status)
    label = status.upper()
    return f'<span style="color:{color}; font-size:1.2em;">●</span> <b style="color:{color};">{label}</b>'


# ── Sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔍 ML Monitor")
    st.markdown("---")
    lookback_hours = st.slider("Lookback (hours)", 1, 720, 168, step=24)
    st.markdown("---")

    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()

    st.markdown("---")
    st.caption(f"Auto-refresh: {config.DASHBOARD_REFRESH_SECONDS}s")
    st.caption(f"DB: {config.MONITORING_DB_PATH.name}")


# ── Load Data ────────────────────────────────────────────────────────────
logs_df = load_inference_logs(lookback_hours)
metrics_df = load_metrics(lookback_hours)


# ── Tab Layout ───────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📋 Overview", "📉 Drift", "📊 Performance", "🏷️ Model Registry"])


# ══════════════════════════════════════════════════════════════════════════
# TAB 1: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("System Overview")

    col1, col2, col3, col4 = st.columns(4)

    # Current model version
    if not logs_df.empty:
        current_version = logs_df["model_version"].iloc[-1]
        total_requests = len(logs_df)
        # Requests per hour
        if len(logs_df) > 1:
            time_span = (logs_df["timestamp"].max() - logs_df["timestamp"].min()).total_seconds() / 3600
            rph = total_requests / max(time_span, 1)
        else:
            rph = 0
    else:
        current_version = "N/A"
        total_requests = 0
        rph = 0

    with col1:
        st.metric("Model Version", f"v{current_version}")
    with col2:
        st.metric("Total Requests", f"{total_requests:,}")
    with col3:
        st.metric("Requests/Hour", f"{rph:.1f}")

    # Latest F1
    if not metrics_df.empty:
        f1_metrics = metrics_df[metrics_df["metric_name"] == "f1"]
        if not f1_metrics.empty:
            latest_f1 = f1_metrics.iloc[-1]
            with col4:
                st.metric("Latest F1", f"{latest_f1['value']:.3f}")
        else:
            with col4:
                st.metric("Latest F1", "N/A")
    else:
        with col4:
            st.metric("Latest F1", "N/A")

    st.markdown("---")

    # Drift Status Traffic Light
    st.subheader("Drift Status")
    if not metrics_df.empty:
        drift_share = metrics_df[metrics_df["metric_name"] == "evidently_drift_share"]
        if not drift_share.empty:
            latest_drift = drift_share.iloc[-1]
            drift_status = latest_drift["status"]
            st.markdown(
                f"**Dataset Drift Share:** {latest_drift['value']:.2%} "
                f"→ {status_indicator(drift_status)}",
                unsafe_allow_html=True,
            )
        else:
            st.info("No drift data available yet. Run the monitoring pipeline.")

        # Feature-level status summary
        psi_metrics = metrics_df[metrics_df["metric_name"] == "psi"]
        if not psi_metrics.empty:
            # Get latest PSI per feature
            latest_psi = psi_metrics.sort_values("timestamp").groupby("feature_name").last()
            status_counts = latest_psi["status"].value_counts()

            cols = st.columns(3)
            for i, status in enumerate(["ok", "warning", "critical"]):
                count = status_counts.get(status, 0)
                with cols[i]:
                    color = get_status_color(status)
                    st.markdown(
                        f'<div style="text-align:center; padding:10px; '
                        f'background:rgba(0,0,0,0.2); border-radius:8px; '
                        f'border: 2px solid {color};">'
                        f'<h2 style="color:{color}; margin:0;">{count}</h2>'
                        f'<p style="color:{color};">Features {status.upper()}</p></div>',
                        unsafe_allow_html=True,
                    )
    else:
        st.info("No monitoring data available yet. Run drift detection first.")

    # Recent predictions chart
    st.markdown("---")
    st.subheader("Prediction Distribution")
    if not logs_df.empty:
        fig = px.histogram(
            logs_df, x="prediction", nbins=30,
            color="predicted_class",
            title="Prediction Probability Distribution",
            labels={"prediction": "P(>50K)", "predicted_class": "Predicted Class"},
            color_discrete_map={0: "#00d2ff", 1: "#ff6b6b"},
        )
        fig.update_layout(
            template="plotly_dark",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# TAB 2: DRIFT
# ══════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Data Drift Analysis")

    if not metrics_df.empty:
        # PSI time series per feature
        psi_df = metrics_df[metrics_df["metric_name"] == "psi"].copy()
        if not psi_df.empty:
            st.subheader("PSI (Population Stability Index) by Feature")

            fig = px.bar(
                psi_df.sort_values("timestamp").groupby("feature_name").last().reset_index(),
                x="feature_name", y="value", color="status",
                title="Latest PSI per Feature",
                labels={"value": "PSI", "feature_name": "Feature"},
                color_discrete_map={"ok": "#00d2ff", "warning": "#f9a825", "critical": "#ff1744"},
            )
            fig.add_hline(y=config.PSI_OK, line_dash="dot", line_color="#00d2ff",
                          annotation_text="OK threshold")
            fig.add_hline(y=config.PSI_WARNING, line_dash="dot", line_color="#ff1744",
                          annotation_text="Critical threshold")
            fig.update_layout(
                template="plotly_dark",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis_tickangle=-45,
            )
            st.plotly_chart(fig, use_container_width=True)

        # K-S p-values
        ks_df = metrics_df[metrics_df["metric_name"] == "ks_pvalue"].copy()
        if not ks_df.empty:
            st.subheader("K-S Test p-values (Numerical Features)")

            fig = px.bar(
                ks_df.sort_values("timestamp").groupby("feature_name").last().reset_index(),
                x="feature_name", y="value", color="status",
                title="Latest K-S p-value per Numerical Feature",
                labels={"value": "p-value", "feature_name": "Feature"},
                color_discrete_map={"ok": "#00d2ff", "critical": "#ff1744"},
            )
            fig.add_hline(y=config.KS_ALPHA, line_dash="dot", line_color="#f9a825",
                          annotation_text=f"alpha={config.KS_ALPHA}")
            fig.update_layout(
                template="plotly_dark",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis_tickangle=-45,
            )
            st.plotly_chart(fig, use_container_width=True)

        # Evidently HTML report
        st.subheader("Evidently Drift Report")
        report_path = config.INCOMING_DIR / "drift_report.html"
        if report_path.exists():
            with open(report_path, "r", encoding="utf-8") as f:
                html_content = f.read()
            import streamlit.components.v1 as components
            components.html(html_content, height=800, scrolling=True)
        else:
            st.info("No Evidently HTML report found. Run drift detection to generate one.")

        # Raw metrics table
        with st.expander("Raw Drift Metrics"):
            drift_metrics = metrics_df[metrics_df["metric_name"].isin(["psi", "ks_pvalue", "evidently_drift_share"])]
            if not drift_metrics.empty:
                st.dataframe(drift_metrics.sort_values("timestamp", ascending=False), use_container_width=True)
    else:
        st.info("No drift data available yet. Run the monitoring pipeline first.")


# ══════════════════════════════════════════════════════════════════════════
# TAB 3: PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("Model Performance")

    if not metrics_df.empty:
        # F1 time series
        f1_df = metrics_df[metrics_df["metric_name"] == "f1"].copy()
        acc_df = metrics_df[metrics_df["metric_name"] == "accuracy"].copy()

        if not f1_df.empty:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("F1 Score Over Time")
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=f1_df["timestamp"], y=f1_df["value"],
                    mode="lines+markers",
                    name="F1",
                    line=dict(color="#00d2ff", width=2),
                    marker=dict(size=8),
                ))
                # Baseline line
                meta_path = config.REFERENCE_DIR / "feature_metadata.json"
                if meta_path.exists():
                    with open(meta_path) as f:
                        meta = json.load(f)
                    baseline_f1 = meta.get("baseline_f1", 0)
                    fig.add_hline(y=baseline_f1, line_dash="dash", line_color="#4caf50",
                                  annotation_text=f"Baseline ({baseline_f1:.3f})")
                    fig.add_hline(y=baseline_f1 * 0.9, line_dash="dot", line_color="#ff1744",
                                  annotation_text="Critical threshold (-10%)")
                fig.update_layout(
                    template="plotly_dark",
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    yaxis_title="F1 Score",
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.subheader("Accuracy Over Time")
                if not acc_df.empty:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=acc_df["timestamp"], y=acc_df["value"],
                        mode="lines+markers",
                        name="Accuracy",
                        line=dict(color="#ab47bc", width=2),
                        marker=dict(size=8),
                    ))
                    fig.update_layout(
                        template="plotly_dark",
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        yaxis_title="Accuracy",
                    )
                    st.plotly_chart(fig, use_container_width=True)

        # Prediction vs Reference distribution
        st.subheader("Prediction Distribution vs Reference")
        if not logs_df.empty:
            ref_path = config.REFERENCE_DIR / "reference_data.csv"
            if ref_path.exists():
                ref_df = pd.read_csv(ref_path)
                fig = go.Figure()
                fig.add_trace(go.Histogram(
                    x=ref_df["target"], name="Reference (Training)",
                    marker_color="#4caf50", opacity=0.7, nbinsx=2,
                ))
                fig.add_trace(go.Histogram(
                    x=logs_df["predicted_class"], name="Current Predictions",
                    marker_color="#ff6b6b", opacity=0.7, nbinsx=2,
                ))
                fig.update_layout(
                    template="plotly_dark",
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    barmode="group",
                    title="Class Distribution: Reference vs Current",
                    xaxis_title="Class",
                    yaxis_title="Count",
                )
                st.plotly_chart(fig, use_container_width=True)

        # Confusion matrix
        if not logs_df.empty:
            labeled = logs_df.dropna(subset=["label_actual"])
            if len(labeled) > 0:
                st.subheader("Confusion Matrix")
                from sklearn.metrics import confusion_matrix
                cm = confusion_matrix(
                    labeled["label_actual"].astype(int),
                    labeled["predicted_class"].astype(int),
                    labels=[0, 1],
                )
                fig = px.imshow(
                    cm,
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    x=["<=50K", ">50K"],
                    y=["<=50K", ">50K"],
                    text_auto=True,
                    color_continuous_scale="Blues",
                )
                fig.update_layout(
                    template="plotly_dark",
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    title="Confusion Matrix (Labeled Data)",
                )
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No performance data available yet. Run the monitoring pipeline first.")


# ══════════════════════════════════════════════════════════════════════════
# TAB 4: MODEL REGISTRY
# ══════════════════════════════════════════════════════════════════════════
with tab4:
    st.header("MLflow Model Registry")

    try:
        import mlflow
        mlflow.set_tracking_uri(config.MLFLOW_BACKEND_URI)
        client = mlflow.MlflowClient()

        # List all model versions
        versions = client.search_model_versions(
            f"name='{config.REGISTERED_MODEL_NAME}'"
        )

        if versions:
            # Build table
            version_data = []
            production_version = None

            for v in versions:
                # Check aliases
                aliases = v.aliases if hasattr(v, "aliases") else []
                is_production = "Production" in aliases

                if is_production:
                    production_version = v.version

                # Get run metrics
                try:
                    run = client.get_run(v.run_id)
                    f1 = run.data.metrics.get("f1_score", None)
                    accuracy = run.data.metrics.get("accuracy", None)
                except Exception:
                    f1 = None
                    accuracy = None

                version_data.append({
                    "Version": v.version,
                    "Status": "PRODUCTION" if is_production else "Available",
                    "F1 Score": f"{f1:.4f}" if f1 else "N/A",
                    "Accuracy": f"{accuracy:.4f}" if accuracy else "N/A",
                    "Created": v.creation_timestamp,
                    "Run ID": v.run_id[:12] + "..." if v.run_id else "N/A",
                    "Aliases": ", ".join(aliases) if aliases else "-",
                })

            version_df = pd.DataFrame(version_data)
            st.dataframe(version_df, use_container_width=True, hide_index=True)

            # Current Production info
            if production_version:
                st.success(f"Current Production model: **v{production_version}**")
            else:
                st.warning("No model is currently in Production!")

            # Manual promote button
            st.markdown("---")
            st.subheader("Promote Model to Production")

            available_versions = [str(v.version) for v in versions]
            selected_version = st.selectbox(
                "Select version to promote:",
                available_versions,
                index=0,
            )

            if st.button("Promote to Production", type="primary"):
                try:
                    client.set_registered_model_alias(
                        name=config.REGISTERED_MODEL_NAME,
                        alias="Production",
                        version=selected_version,
                    )
                    st.success(f"Version {selected_version} promoted to Production!")
                    st.cache_data.clear()
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to promote: {e}")

        else:
            st.info("No models registered yet. Run 'make train' to create the baseline model.")

        # MLflow Experiments summary
        st.markdown("---")
        st.subheader("Experiment Runs")
        experiments = client.search_experiments()
        for exp in experiments:
            if exp.name.startswith("_"):  # skip default
                continue
            runs = client.search_runs(
                experiment_ids=[exp.experiment_id],
                order_by=["start_time DESC"],
                max_results=10,
            )
            if runs:
                st.markdown(f"**{exp.name}** ({len(runs)} runs)")
                run_data = []
                for r in runs:
                    run_data.append({
                        "Run ID": r.info.run_id[:12] + "...",
                        "Status": r.info.status,
                        "F1": f"{r.data.metrics.get('f1_score', 0):.4f}",
                        "Accuracy": f"{r.data.metrics.get('accuracy', 0):.4f}",
                        "Start Time": datetime.fromtimestamp(r.info.start_time / 1000).strftime("%Y-%m-%d %H:%M"),
                    })
                st.dataframe(pd.DataFrame(run_data), use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Could not connect to MLflow: {e}")
        st.info("Make sure the MLflow backend database exists (run 'make train' first).")
