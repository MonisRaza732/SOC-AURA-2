"""
SOC-AURA 2.0 - Analyst Dashboard (Streamlit)
==============================================
7-tab professional Security Operations dashboard with:
  1. Live Feed - Real-time alert stream with tool badges
  2. Correlation - Temporal co-occurrence heatmap
  3. ML Analysis - DBSCAN cluster viz + cross-validation metrics
  4. Kill Chain - Animated kill-chain progression timeline
  5. LLM Reasoning - LLM explanation cards with per-stage narrative
  6. Confidence - Dempster-Shafer belief/plausibility bands
  7. History - Cross-run threat escalation trend chart

Design: Midnight Slate (dark navy, slate grays, amber/red accents)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
import json
import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import run_pipeline

# ==============================================================
# PAGE CONFIG
# ==============================================================
st.set_page_config(
    page_title="SOC-AURA 2.0 | Ransomware Kill-Chain Reasoning",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================
# CUSTOM CSS - Midnight Slate Professional Theme
# ==============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --bg-primary: #0f1729;
        --bg-secondary: #162040;
        --bg-card: #1a2744;
        --bg-card-hover: #1f3058;
        --border-color: #2a3f6f;
        --text-primary: #e8edf5;
        --text-secondary: #8896b3;
        --text-muted: #5a6a8a;
        --accent-blue: #3b82f6;
        --accent-amber: #f59e0b;
        --accent-red: #ef4444;
        --accent-green: #22c55e;
        --accent-purple: #8b5cf6;
        --accent-cyan: #06b6d4;
        --gradient-1: linear-gradient(135deg, #3b82f6, #8b5cf6);
        --shadow-card: 0 4px 24px rgba(0, 0, 0, 0.3);
        --shadow-glow: 0 0 20px rgba(59, 130, 246, 0.15);
    }

    .stApp {
        background: var(--bg-primary) !important;
        font-family: 'Inter', sans-serif !important;
        color: var(--text-primary) !important;
    }
    .main .block-container {
        padding: 1rem 2rem 2rem 2rem;
        max-width: 100%;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1526 0%, #162040 100%) !important;
        border-right: 1px solid var(--border-color) !important;
    }
    [data-testid="stSidebar"] * { color: var(--text-primary) !important; }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Inter', sans-serif !important;
        color: var(--text-primary) !important;
        font-weight: 700 !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px; background: var(--bg-secondary);
        border-radius: 12px; padding: 4px;
        border: 1px solid var(--border-color);
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent; border-radius: 8px;
        color: var(--text-secondary); font-weight: 500;
        font-size: 0.9rem; padding: 8px 16px; border: none;
    }
    .stTabs [aria-selected="true"] {
        background: var(--accent-blue) !important;
        color: white !important; font-weight: 600;
    }
    [data-testid="stMetric"] {
        background: var(--bg-card); border: 1px solid var(--border-color);
        border-radius: 12px; padding: 16px 20px;
        box-shadow: var(--shadow-card); transition: all 0.3s ease;
    }
    [data-testid="stMetric"]:hover {
        border-color: var(--accent-blue);
        box-shadow: var(--shadow-glow); transform: translateY(-2px);
    }
    [data-testid="stMetric"] label {
        color: var(--text-secondary) !important; font-size: 0.8rem !important;
        font-weight: 500 !important; text-transform: uppercase !important;
        letter-spacing: 0.5px !important;
    }
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: var(--text-primary) !important; font-weight: 800 !important;
        font-size: 1.6rem !important;
    }

    .alert-card {
        background: var(--bg-card); border: 1px solid var(--border-color);
        border-radius: 12px; padding: 16px; margin: 8px 0;
        box-shadow: var(--shadow-card); transition: all 0.3s ease;
    }
    .alert-card:hover { border-color: var(--accent-blue); transform: translateY(-1px); }

    .threat-banner {
        padding: 20px 28px; border-radius: 14px; font-weight: 700;
        font-size: 1.1rem; text-align: center; letter-spacing: 0.5px;
        margin-bottom: 20px; box-shadow: var(--shadow-card);
    }
    .threat-emergency { background: linear-gradient(135deg, #991b1b, #dc2626); border: 1px solid #ef4444; color: white; animation: pulse-glow 2s infinite; }
    .threat-critical { background: linear-gradient(135deg, #9a3412, #ea580c); border: 1px solid #f97316; color: white; }
    .threat-severe { background: linear-gradient(135deg, #92400e, #d97706); border: 1px solid #f59e0b; color: white; }
    .threat-high { background: linear-gradient(135deg, #854d0e, #ca8a04); border: 1px solid #eab308; color: white; }
    .threat-elevated { background: linear-gradient(135deg, #1e3a5f, #2563eb); border: 1px solid #3b82f6; color: white; }
    .threat-low { background: linear-gradient(135deg, #14532d, #16a34a); border: 1px solid #22c55e; color: white; }

    .stage-chip {
        display: inline-block; padding: 4px 14px; border-radius: 20px;
        font-size: 0.8rem; font-weight: 600; color: white;
    }
    .kill-chain-step {
        display: inline-block; padding: 8px 16px; border-radius: 8px;
        margin: 4px; font-weight: 600; font-size: 0.85rem;
    }
    .info-box {
        background: var(--bg-card); border-left: 4px solid var(--accent-blue);
        border-radius: 0 10px 10px 0; padding: 14px 18px; margin: 10px 0;
        color: var(--text-secondary); font-size: 0.9rem;
    }
    .cv-card {
        background: var(--bg-card); border: 1px solid var(--border-color);
        border-radius: 12px; padding: 18px; margin: 8px 0;
        box-shadow: var(--shadow-card);
    }
    .cv-card-best {
        background: var(--bg-card); border: 2px solid var(--accent-green);
        border-radius: 12px; padding: 18px; margin: 8px 0;
        box-shadow: 0 0 20px rgba(34,197,94,0.15);
    }
    hr { border: none; border-top: 1px solid var(--border-color); margin: 1.5rem 0; }

    .stButton > button {
        background: var(--gradient-1) !important; color: white !important;
        border: none !important; border-radius: 10px !important;
        font-weight: 600 !important; padding: 8px 24px !important;
        font-size: 0.9rem !important; transition: all 0.3s ease !important;
        box-shadow: 0 4px 14px rgba(59, 130, 246, 0.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(59, 130, 246, 0.5) !important;
    }

    @keyframes pulse-glow {
        0%, 100% { box-shadow: 0 0 15px rgba(239, 68, 68, 0.4); }
        50% { box-shadow: 0 0 30px rgba(239, 68, 68, 0.7); }
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================
# PLOTLY THEME (no xaxis/yaxis so charts can set their own)
# ==============================================================
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(22,32,64,0.5)",
    font=dict(family="Inter", color="#e8edf5", size=12),
    margin=dict(l=40, r=40, t=50, b=40),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#8896b3")),
    hoverlabel=dict(bgcolor="#1a2744", font_size=12, font_color="#e8edf5"),
)

GRID_STYLE = dict(gridcolor="#2a3f6f", zerolinecolor="#2a3f6f")
STAGE_COLORS = ["#4ade80", "#60a5fa", "#fbbf24", "#f97316", "#ef4444", "#dc2626", "#991b1b"]


# ==============================================================
# SIDEBAR
# ==============================================================
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 10px 0 20px 0;">
        <div style="font-size: 2.8rem; margin-bottom: 4px;">🛡️</div>
        <div style="font-size: 1.5rem; font-weight: 800; background: linear-gradient(135deg, #3b82f6, #8b5cf6); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">SOC-AURA 2.0</div>
        <div style="font-size: 0.75rem; color: #5a6a8a; letter-spacing: 2px; text-transform: uppercase; margin-top: 4px;">Ransomware Kill-Chain Reasoning</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    api_key = st.text_input("🔑 Gemini API Key (optional)", type="password",
        help="Enter your Google Gemini API key for live LLM reasoning. Leave blank for rule-based mode.")
    
    st.markdown("#### ⚙️ Data Generation Settings")
    n_benign = st.slider("Benign Alerts (Noise)", min_value=50, max_value=500, value=120, step=10,
                         help="Amount of background noise traffic to generate.")
    n_attack = st.slider("Attack Alerts (Per Stage)", min_value=5, max_value=100, value=18, step=1,
                         help="Number of malicious alerts per kill-chain stage (6 stages total).")

    regenerate = st.checkbox("🔄 Force regenerate data", value=False)
    if st.button("▶️ Run Analysis Pipeline", use_container_width=True):
        st.session_state["run_triggered"] = True
    st.markdown("---")
    st.markdown("""
    <div style="font-size: 0.78rem; color: #5a6a8a; line-height: 1.6;">
        <strong style="color: #8896b3;">About</strong><br>
        Data-mining driven system that correlates low-confidence SOC alerts
        and uses LLM reasoning to infer ransomware kill-chain stages with
        explicit uncertainty quantification.
    </div>
    """, unsafe_allow_html=True)


# ==============================================================
# RUN PIPELINE
# ==============================================================
@st.cache_data(show_spinner=False)
def cached_pipeline(regen: bool, _api_key: str, n_benign: int, n_attack: int):
    return run_pipeline(
        regenerate_data=regen, 
        api_key=_api_key if _api_key else None,
        n_benign=n_benign, 
        n_attack_per_stage=n_attack
    )

if st.session_state.get("run_triggered") or "results" not in st.session_state:
    with st.spinner("🔄 Running SOC-AURA 2.0 Pipeline... Training models, correlating signals, reasoning about threats..."):
        try:
            results = cached_pipeline(regenerate, api_key, n_benign, n_attack)
            st.session_state["results"] = results
            st.session_state["run_triggered"] = False
        except Exception as e:
            st.error(f"Pipeline error: {e}")
            st.stop()

results = st.session_state.get("results")
if results is None:
    st.info("Click **Run Analysis Pipeline** in the sidebar to begin.")
    st.stop()


# ==============================================================
# HEADER - Threat Level Banner
# ==============================================================
threat = results["threat_level"]
threat_css_class = f"threat-{threat.get('level', 'low').lower()}"

st.markdown(f"""
<div class="threat-banner {threat_css_class}">
    {threat.get('icon', '🛡️')} THREAT LEVEL: {threat.get('level', 'UNKNOWN')} &mdash; {threat.get('message', '')}
</div>
""", unsafe_allow_html=True)

col1, col2, col3, col4, col5, col6 = st.columns(6)
with col1:
    st.metric("Total Alerts", results["alert_summary"]["total_alerts"])
with col2:
    st.metric("Time Windows", len(results["windows"]))
with col3:
    st.metric("Max Kill-Chain Stage", f"Stage {threat.get('max_stage_reached', 0)}")
with col4:
    assessment = results["combined_assessment"]
    st.metric("Overall Belief", f"{assessment.get('overall_belief', 0):.0%}")
with col5:
    st.metric("Uncertainty", f"{assessment.get('overall_uncertainty', 0):.0%}")
with col6:
    st.metric("Best ML Model", results.get("best_model_name", "RF"))


# ==============================================================
# INCIDENT RESPONSE & REPORTING (SIDEBAR)
# ==============================================================
with st.sidebar:
    st.markdown("### 🛡️ Incident Response")
    st.markdown("<div style='font-size:0.85rem; color:#8896b3; margin-bottom: 10px;'>Simulate auto-remediation playbooks against critical threats.</div>", unsafe_allow_html=True)
    
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🔒 Isolate Host", help="Disconnect compromised host from the network."):
            st.toast("Playbook Executed: Host isolated successfully.", icon="✅")
    with col_btn2:
        if st.button("🛑 Block IP", help="Block attacker C2 IP at the firewall."):
            st.toast("Playbook Executed: Attacker IP blocked.", icon="✅")

    st.markdown("---")
    st.markdown("### 📄 Threat Intelligence")
    
    # Generate Report Text
    report_text = f"""
================================================
  SOC-AURA 2.0 INCIDENT REPORT
================================================
Date/Time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Threat Level: {results['threat_level'].get('level', 'Unknown')}
Max Kill-Chain Stage Reached: Stage {results['threat_level'].get('max_stage_reached', 0)}
Overall AI Confidence: {results.get('combined_assessment', {}).get('overall_belief', 0):.1%}
Uncertainty: {results.get('combined_assessment', {}).get('overall_uncertainty', 0):.1%}

-- STATISTICS --
Total Alerts Analyzed: {len(results.get('alerts_df', []))}
Time Windows Correlated: {len(results.get('windows', []))}
Best ML Model Used: {results.get('best_model_name', 'Unknown')}

-- RECOMMENDED ACTIONS --
1. Isolate compromised hosts immediately.
2. Block external IP addresses associated with lateral movement.
3. Initiate incident response protocol for ransomware pre-encryption staging.
================================================
"""
    
    st.download_button(
        label="📥 Download Incident Report",
        data=report_text,
        file_name=f"SOC_AURA_Incident_Report_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.txt",
        mime="text/plain",
        use_container_width=True
    )


# ==============================================================
# TABS
# ==============================================================
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🔴 Live Feed",
    "🕸️ Correlation",
    "🤖 ML Analysis",
    "⚔️ Kill Chain",
    "🧠 LLM Reasoning",
    "📊 Confidence",
    "🕰️ History",
])


# ────────────────────────────────────────────
# TAB 1: LIVE FEED
# ────────────────────────────────────────────
with tab1:
    st.markdown("### 📡 Real-Time Alert Stream")
    st.markdown('<div class="info-box">Showing all ingested SOC alerts sorted by timestamp with tool badges and severity indicators.</div>', unsafe_allow_html=True)

    alerts_df = results["alerts_df"]

    # Show raw ground-truth breakdown if available
    if "ground_truth_stage" in alerts_df.columns:
        malicious_count = len(alerts_df[alerts_df["ground_truth_stage"] > 0])
        benign_count = len(alerts_df[alerts_df["ground_truth_stage"] == 0])
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.metric("🟢 Benign Alerts (Background Noise)", benign_count)
        with col_m2:
            st.metric("🔴 Malicious Alerts (Attack Activity)", malicious_count)
        st.markdown("<br>", unsafe_allow_html=True)

    col_a, col_b = st.columns([1, 2])
    with col_a:
        tool_counts = alerts_df["source_tool"].value_counts()
        fig_tool = go.Figure(data=[go.Pie(
            labels=tool_counts.index, values=tool_counts.values, hole=0.55,
            marker=dict(colors=["#8b5cf6", "#06b6d4", "#f97316"]),
            textfont=dict(color="white", size=13),
        )])
        fig_tool.update_layout(title=dict(text="Alert Source Distribution", font=dict(size=15)),
                               **PLOTLY_LAYOUT, height=300, showlegend=True)
        st.plotly_chart(fig_tool, use_container_width=True)

    with col_b:
        fig_sev = go.Figure()
        for tool, color in [("EDR", "#8b5cf6"), ("SIEM", "#06b6d4"), ("NDR", "#f97316")]:
            tool_df = alerts_df[alerts_df["source_tool"] == tool]
            fig_sev.add_trace(go.Scatter(
                x=tool_df["timestamp"], y=tool_df["severity"],
                mode="markers", name=tool,
                marker=dict(color=color, size=6, opacity=0.7),
                hovertemplate="<b>%{text}</b><br>Severity: %{y:.2f}<br>Time: %{x}",
                text=tool_df["alert_type"],
            ))
        fig_sev.update_layout(title=dict(text="Alert Severity Over Time", font=dict(size=15)),
                              xaxis=dict(title="Timestamp", **GRID_STYLE),
                              yaxis=dict(title="Severity", **GRID_STYLE),
                              **PLOTLY_LAYOUT, height=300)
        st.plotly_chart(fig_sev, use_container_width=True)

    st.markdown("#### 📋 Alert Detail Feed")
    display_cols = ["timestamp", "source_tool", "alert_type", "severity", "host", "description"]
    display_df = alerts_df[display_cols].copy()
    display_df["severity"] = display_df["severity"].round(3)
    display_df = display_df.sort_values("timestamp", ascending=False)
    if "ground_truth_stage" in alerts_df.columns:
        display_df["stage"] = alerts_df["ground_truth_stage"]
    st.dataframe(display_df.head(100), use_container_width=True, height=400)


# ────────────────────────────────────────────
# TAB 2: CORRELATION
# ────────────────────────────────────────────
with tab2:
    st.markdown("### 🕸️ Temporal Correlation Analysis")
    st.markdown('<div class="info-box">Alerts grouped into 5-minute sliding windows. Cross-tool co-occurrence reveals which tools fire simultaneously.</div>', unsafe_allow_html=True)

    col_h1, col_h2 = st.columns(2)
    with col_h1:
        co_occ = results["co_occurrence"]
        fig_heatmap = go.Figure(data=go.Heatmap(
            z=co_occ.values, x=co_occ.columns.tolist(), y=co_occ.index.tolist(),
            colorscale=[[0, "#0f1729"], [0.5, "#3b82f6"], [1, "#f59e0b"]],
            texttemplate="%{z}", textfont=dict(size=16, color="white"),
        ))
        fig_heatmap.update_layout(title=dict(text="Cross-Tool Co-occurrence Matrix", font=dict(size=15)),
                                  **PLOTLY_LAYOUT, height=350)
        st.plotly_chart(fig_heatmap, use_container_width=True)

    with col_h2:
        corr_df = results["correlation_df"]
        fig_corr = go.Figure()
        fig_corr.add_trace(go.Bar(
            x=corr_df["window_id"], y=corr_df["cross_tool_score"],
            marker_color=["#ef4444" if s >= 0.6 else "#f59e0b" if s >= 0.3 else "#22c55e"
                          for s in corr_df["cross_tool_score"]],
        ))
        fig_corr.add_hline(y=0.5, line_dash="dash", line_color="#ef4444",
                           annotation_text="High Correlation Threshold")
        fig_corr.update_layout(title=dict(text="Cross-Tool Correlation Score per Window", font=dict(size=15)),
                               xaxis=dict(title="Window ID", **GRID_STYLE),
                               yaxis=dict(title="Correlation Score", **GRID_STYLE),
                               **PLOTLY_LAYOUT, height=350)
        st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown("#### Window Activity Timeline")
    fig_timeline = go.Figure()
    fig_timeline.add_trace(go.Scatter(
        x=corr_df["window_id"], y=corr_df["alert_count"],
        mode="lines+markers", name="Alert Count",
        line=dict(color="#3b82f6", width=2), marker=dict(size=6),
    ))
    fig_timeline.add_trace(go.Scatter(
        x=corr_df["window_id"], y=corr_df["tool_diversity"],
        mode="lines+markers", name="Tool Diversity",
        line=dict(color="#f59e0b", width=2), marker=dict(size=6),
        yaxis="y2",
    ))
    fig_timeline.update_layout(
        title=dict(text="Alert Volume & Tool Diversity Across Windows", font=dict(size=15)),
        xaxis=dict(title="Window ID", **GRID_STYLE),
        yaxis=dict(title="Alert Count", **GRID_STYLE),
        yaxis2=dict(title="Tool Diversity", overlaying="y", side="right", **GRID_STYLE),
        **PLOTLY_LAYOUT, height=350,
    )
    st.plotly_chart(fig_timeline, use_container_width=True)


# ────────────────────────────────────────────
# TAB 3: ML ANALYSIS + CROSS-VALIDATION
# ────────────────────────────────────────────
with tab3:
    st.markdown("### 🤖 Machine Learning Analysis & Cross-Validation")
    st.markdown('<div class="info-box">Multiple classifiers trained with Stratified K-Fold Cross-Validation. Best model selected by macro F1. DBSCAN clusters + Isolation Forest anomaly scoring provide the foundation.</div>', unsafe_allow_html=True)

    ml_df = results["ml_results"]

    # ---- Cross-Validation Model Comparison ----
    st.markdown("#### 🏆 Cross-Validation Model Comparison")
    cv_scores = results.get("cv_results", {})
    best_name = results.get("best_model_name", "")

    if cv_scores:
        # Model comparison bar chart
        model_names = list(cv_scores.keys())
        accuracies = [cv_scores[m]["accuracy"] for m in model_names]
        precisions = [cv_scores[m]["precision"] for m in model_names]
        recalls = [cv_scores[m]["recall"] for m in model_names]
        f1s = [cv_scores[m]["f1"] for m in model_names]

        fig_cv = go.Figure()
        fig_cv.add_trace(go.Bar(name="Accuracy", x=model_names, y=accuracies, marker_color="#3b82f6"))
        fig_cv.add_trace(go.Bar(name="Precision", x=model_names, y=precisions, marker_color="#8b5cf6"))
        fig_cv.add_trace(go.Bar(name="Recall", x=model_names, y=recalls, marker_color="#06b6d4"))
        fig_cv.add_trace(go.Bar(name="F1 Score", x=model_names, y=f1s, marker_color="#22c55e"))
        fig_cv.update_layout(
            title=dict(text="Cross-Validated Metrics Across Models (Stratified K-Fold)", font=dict(size=15)),
            xaxis=dict(title="Model", **GRID_STYLE),
            yaxis=dict(title="Score", range=[0, 1.05], **GRID_STYLE),
            barmode="group",
            **PLOTLY_LAYOUT, height=380,
        )
        st.plotly_chart(fig_cv, use_container_width=True)

        # Model cards
        cols = st.columns(len(model_names))
        for i, name in enumerate(model_names):
            scores = cv_scores[name]
            is_best = name == best_name
            with cols[i]:
                card_class = "cv-card-best" if is_best else "cv-card"
                badge = ' <span style="color:#22c55e;font-weight:800;">★ BEST</span>' if is_best else ""
                st.markdown(f"""
                <div class="{card_class}">
                    <div style="font-weight:700;font-size:0.95rem;color:{'#22c55e' if is_best else '#e8edf5'};">
                        {name}{badge}
                    </div>
                    <div style="margin-top:8px;font-size:0.82rem;color:#8896b3;">
                        <div>Accuracy: <strong style="color:#3b82f6">{scores['accuracy']:.1%}</strong> (&plusmn;{scores['accuracy_std']:.1%})</div>
                        <div>Precision: <strong style="color:#8b5cf6">{scores['precision']:.1%}</strong> (&plusmn;{scores['precision_std']:.1%})</div>
                        <div>Recall: <strong style="color:#06b6d4">{scores['recall']:.1%}</strong> (&plusmn;{scores['recall_std']:.1%})</div>
                        <div>F1 Score: <strong style="color:#22c55e">{scores['f1']:.1%}</strong> (&plusmn;{scores['f1_std']:.1%})</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("---")

    # ---- Classification Metrics for Best Model ----
    class_metrics = results.get("classification_metrics", {})
    if class_metrics:
        st.markdown(f"#### 📊 Best Model Classification Report ({best_name})")
        col_cm1, col_cm2 = st.columns(2)

        with col_cm1:
            # Per-class metrics table
            per_class_data = []
            for label in ["NORMAL", "SUSPICIOUS", "CRITICAL"]:
                per_class_data.append({
                    "Class": label,
                    "Precision": class_metrics.get("precision_per_class", {}).get(label, 0),
                    "Recall": class_metrics.get("recall_per_class", {}).get(label, 0),
                    "F1 Score": class_metrics.get("f1_per_class", {}).get(label, 0),
                })
            st.dataframe(pd.DataFrame(per_class_data), use_container_width=True, hide_index=True)

            col_m_a, col_m_b, col_m_c, col_m_d = st.columns(4)
            with col_m_a:
                st.metric("Accuracy", f"{class_metrics.get('accuracy', 0):.1%}")
            with col_m_b:
                st.metric("Macro Precision", f"{class_metrics.get('precision_macro', 0):.1%}")
            with col_m_c:
                st.metric("Macro Recall", f"{class_metrics.get('recall_macro', 0):.1%}")
            with col_m_d:
                st.metric("Macro F1", f"{class_metrics.get('f1_macro', 0):.1%}")

        with col_cm2:
            # Confusion Matrix
            conf_mat = results.get("confusion_matrix")
            if conf_mat is not None:
                labels = ["NORMAL", "SUSPICIOUS", "CRITICAL"]
                fig_cm = go.Figure(data=go.Heatmap(
                    z=conf_mat, x=labels, y=labels,
                    colorscale=[[0, "#0f1729"], [0.5, "#3b82f6"], [1, "#ef4444"]],
                    texttemplate="%{z}", textfont=dict(size=18, color="white"),
                ))
                fig_cm.update_layout(
                    title=dict(text="Confusion Matrix", font=dict(size=15)),
                    xaxis=dict(title="Predicted", **GRID_STYLE),
                    yaxis=dict(title="Actual", autorange="reversed", **GRID_STYLE),
                    **PLOTLY_LAYOUT, height=350,
                )
                st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown("---")

    # ---- DBSCAN + Anomaly Visualization ----
    st.markdown("#### 🔬 Clustering & Anomaly Detection")
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        fig_pca = go.Figure()
        for label, color in [("NORMAL", "#22c55e"), ("SUSPICIOUS", "#f59e0b"), ("CRITICAL", "#ef4444")]:
            subset = ml_df[ml_df["risk_label"] == label]
            fig_pca.add_trace(go.Scatter(
                x=subset["pca_x"], y=subset["pca_y"],
                mode="markers", name=label,
                marker=dict(color=color, size=10, opacity=0.8, line=dict(width=1, color="#0f1729")),
                hovertemplate=f"<b>{label}</b><br>Anomaly: %{{customdata:.3f}}<br>Window: %{{text}}",
                customdata=subset["anomaly_score"], text=subset["window_id"],
            ))
        fig_pca.update_layout(
            title=dict(text="DBSCAN Clusters (PCA Projection)", font=dict(size=15)),
            xaxis=dict(title="PCA Component 1", **GRID_STYLE),
            yaxis=dict(title="PCA Component 2", **GRID_STYLE),
            **PLOTLY_LAYOUT, height=400,
        )
        st.plotly_chart(fig_pca, use_container_width=True)

    with col_m2:
        fig_anomaly = go.Figure()
        fig_anomaly.add_trace(go.Bar(
            x=ml_df["window_id"], y=ml_df["anomaly_score"],
            marker_color=["#ef4444" if s >= 0.65 else "#f59e0b" if s >= 0.35 else "#22c55e"
                          for s in ml_df["anomaly_score"]],
            hovertemplate="Window %{x}<br>Anomaly Score: %{y:.3f}<br>Risk: %{text}",
            text=ml_df["risk_label"],
        ))
        fig_anomaly.add_hline(y=0.65, line_dash="dash", line_color="#ef4444",
                              annotation_text="Critical Threshold", annotation_font_color="#ef4444")
        fig_anomaly.add_hline(y=0.35, line_dash="dash", line_color="#f59e0b",
                              annotation_text="Suspicious Threshold", annotation_font_color="#f59e0b")
        fig_anomaly.update_layout(
            title=dict(text="Anomaly Score per Window", font=dict(size=15)),
            xaxis=dict(title="Window ID", **GRID_STYLE),
            yaxis=dict(title="Anomaly Score", **GRID_STYLE),
            **PLOTLY_LAYOUT, height=400,
        )
        st.plotly_chart(fig_anomaly, use_container_width=True)

    # Feature importance
    st.markdown("#### 💡 Top Attack Indicators (Feature Importances)")
    top_feats = results["top_features"]
    if top_feats:
        feat_names = [f[0] for f in top_feats]
        feat_values = [f[1] for f in top_feats]
        fig_feat = go.Figure(go.Bar(
            x=feat_values, y=feat_names, orientation="h",
            marker_color=["#3b82f6" if i < 3 else "#8b5cf6" if i < 6 else "#06b6d4"
                          for i in range(len(feat_names))],
        ))
        fig_feat.update_layout(
            title=dict(text=f"Feature Importances ({best_name})", font=dict(size=15)),
            xaxis=dict(title="Importance Score", **GRID_STYLE),
            yaxis=dict(autorange="reversed", **GRID_STYLE),
            **PLOTLY_LAYOUT, height=350,
        )
        st.plotly_chart(fig_feat, use_container_width=True)

    col_r1, col_r2, col_r3 = st.columns(3)
    risk_counts = ml_df["risk_label"].value_counts()
    with col_r1:
        st.metric("🟢 Normal Windows", risk_counts.get("NORMAL", 0))
    with col_r2:
        st.metric("🟡 Suspicious Windows", risk_counts.get("SUSPICIOUS", 0))
    with col_r3:
        st.metric("🔴 Critical Windows", risk_counts.get("CRITICAL", 0))


# ────────────────────────────────────────────
# TAB 4: KILL CHAIN
# ────────────────────────────────────────────
with tab4:
    st.markdown("### ⚔️ Ransomware Kill-Chain Progression")
    st.markdown('<div class="info-box">Tracks the inferred ransomware kill-chain progression through time. Each stage is detected via combined ML + LLM reasoning.</div>', unsafe_allow_html=True)

    timeline = results["timeline"]
    classifier = results["classifier"]

    progression = classifier.get_progression_summary()
    if progression:
        stages_html = ""
        for p in progression:
            stages_html += f'<span class="kill-chain-step" style="background:{p["color"]}; color:white;">{p["icon"]} Stage {p["stage"]}: {p["stage_name"]}</span> &#8594; '
        stages_html = stages_html.rstrip(" &#8594; ")
        st.markdown(f"""
        <div style="background: var(--bg-card); border: 1px solid var(--border-color);
                    border-radius: 12px; padding: 20px; margin-bottom: 20px; text-align: center;">
            <div style="font-size: 0.8rem; color: #5a6a8a; text-transform: uppercase;
                        letter-spacing: 1px; margin-bottom: 10px;">Detected Attack Progression</div>
            {stages_html}
        </div>
        """, unsafe_allow_html=True)

    if timeline:
        t_df = pd.DataFrame(timeline)
        fig_kc = go.Figure()
        fig_kc.add_trace(go.Scatter(
            x=list(range(len(t_df))), y=t_df["stage"],
            mode="lines+markers",
            line=dict(color="#3b82f6", width=3, shape="spline"),
            marker=dict(size=12, color=[STAGE_COLORS[s] for s in t_df["stage"]],
                        line=dict(width=2, color="#0f1729")),
            hovertemplate="<b>%{text}</b><br>Stage: %{y}<br>Confidence: %{customdata:.0%}",
            text=t_df["stage_name"], customdata=t_df["confidence"],
        ))
        stage_labels = {i: f"S{i}: {info['name'][:20]}" for i, info in classifier.STAGES.items()}
        fig_kc.update_layout(
            title=dict(text="Kill-Chain Stage Progression Over Time", font=dict(size=15)),
            xaxis=dict(title="Window Sequence", **GRID_STYLE),
            yaxis=dict(title="Kill-Chain Stage", tickvals=list(range(7)),
                       ticktext=[stage_labels[i] for i in range(7)],
                       range=[-0.5, 6.5], **GRID_STYLE),
            **PLOTLY_LAYOUT, height=450,
        )
        st.plotly_chart(fig_kc, use_container_width=True)

        col_k1, col_k2 = st.columns(2)
        with col_k1:
            stage_dist = classifier.get_stage_distribution()
            if stage_dist:
                fig_dist = go.Figure(data=[go.Pie(
                    labels=list(stage_dist.keys()), values=list(stage_dist.values()),
                    hole=0.5, marker=dict(colors=STAGE_COLORS[:len(stage_dist)]),
                    textfont=dict(color="white", size=11),
                )])
                fig_dist.update_layout(title=dict(text="Stage Distribution", font=dict(size=15)),
                                       **PLOTLY_LAYOUT, height=350)
                st.plotly_chart(fig_dist, use_container_width=True)

        with col_k2:
            transitions = classifier.stage_transitions
            if transitions:
                st.markdown("#### 🔀 Stage Transitions Detected")
                for t in transitions:
                    icon = "⚡" if t["transition"] == "JUMP" else "📈"
                    st.markdown(f"""
                    <div class="alert-card">
                        <span style="font-size: 1.2rem;">{icon}</span>
                        <strong>{t['transition']}</strong>: Stage {t['from_stage']} &#8594; Stage {t['to_stage']}
                        <br><span style="color: #5a6a8a; font-size: 0.8rem;">{t['timestamp']}</span>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No significant stage transitions detected.")


# ────────────────────────────────────────────
# TAB 5: LLM REASONING
# ────────────────────────────────────────────
with tab5:
    st.markdown("### 🧠 LLM Semantic Reasoning")
    mode_label = results["resolver_mode"]
    st.markdown(f'<div class="info-box">Resolver Mode: <strong>{mode_label}</strong> &mdash; Each alert window is semantically analyzed to resolve ambiguity and infer the most likely kill-chain stage with explicit uncertainty expression.</div>', unsafe_allow_html=True)

    llm_results = results["llm_results"]
    attack_inferences = [r for r in llm_results if r.get("inferred_stage", 0) > 0]
    benign_count = len(llm_results) - len(attack_inferences)

    col_l1, col_l2, col_l3 = st.columns(3)
    with col_l1:
        st.metric("Attack-Stage Windows", len(attack_inferences))
    with col_l2:
        st.metric("Benign Windows", benign_count)
    with col_l3:
        avg_conf = np.mean([r["confidence"] for r in attack_inferences]) if attack_inferences else 0
        st.metric("Avg Attack Confidence", f"{avg_conf:.0%}")

    st.markdown("#### 📝 Reasoning Narratives (Attack Windows)")
    for inf in sorted(attack_inferences, key=lambda x: x.get("inferred_stage", 0)):
        stage = inf.get("inferred_stage", 0)
        stage_info = classifier.STAGES.get(stage, {})
        conf = inf.get("confidence", 0)
        conf_color = "#22c55e" if conf >= 0.7 else "#f59e0b" if conf >= 0.4 else "#ef4444"

        evidence_html = "".join(f"<li>{e}</li>" for e in inf.get("key_evidence", []))
        uncertainty_html = "".join(f"<li>{u}</li>" for u in inf.get("uncertainty_factors", []))

        alt_stage = inf.get("alternative_stage")
        alt_conf = inf.get("alternative_confidence")
        alt_html = f"<br><span style='color: #5a6a8a; font-size: 0.8rem;'>Alternative: Stage {alt_stage} ({alt_conf:.0%} confidence)</span>" if alt_stage else ""

        st.markdown(f"""
        <div class="alert-card" style="border-left: 4px solid {stage_info.get('color', '#3b82f6')};">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <div>
                    <span style="font-size: 1.3rem;">{stage_info.get('icon', '?')}</span>
                    <strong style="font-size: 1.05rem;"> Stage {stage}: {stage_info.get('name', 'Unknown')}</strong>
                    <span class="stage-chip" style="background: {stage_info.get('color', '#3b82f6')}; margin-left: 8px;">
                        Window #{inf.get('window_id', '?')}
                    </span>
                </div>
                <div style="text-align: right;">
                    <div style="font-size: 0.75rem; color: #5a6a8a; text-transform: uppercase;">Confidence</div>
                    <div style="font-size: 1.4rem; font-weight: 800; color: {conf_color};">{conf:.0%}</div>
                </div>
            </div>
            <p style="color: #c5cee0; font-size: 0.9rem; margin: 8px 0;">{inf.get('reasoning', '')}</p>
            <div style="display: flex; gap: 20px;">
                <div style="flex: 1;">
                    <div style="color: #22c55e; font-size: 0.8rem; font-weight: 600; margin-bottom: 4px;">Key Evidence</div>
                    <ul style="color: #8896b3; font-size: 0.82rem; margin: 0; padding-left: 18px;">{evidence_html}</ul>
                </div>
                <div style="flex: 1;">
                    <div style="color: #f59e0b; font-size: 0.8rem; font-weight: 600; margin-bottom: 4px;">Uncertainty Factors</div>
                    <ul style="color: #8896b3; font-size: 0.82rem; margin: 0; padding-left: 18px;">{uncertainty_html}</ul>
                </div>
            </div>
            <div style="margin-top: 10px; padding-top: 8px; border-top: 1px solid #2a3f6f;">
                <span style="color: #3b82f6; font-size: 0.82rem; font-weight: 600;">Action:</span>
                <span style="color: #c5cee0; font-size: 0.82rem;"> {inf.get('recommended_action', 'N/A')}</span>
                {alt_html}
            </div>
        </div>
        """, unsafe_allow_html=True)


# ────────────────────────────────────────────
# TAB 6: CONFIDENCE (Dempster-Shafer)
# ────────────────────────────────────────────
with tab6:
    st.markdown("### 📊 Dempster-Shafer Confidence Analysis")
    st.markdown('<div class="info-box">Uses Dempster-Shafer Theory of Evidence to combine ML, LLM, and signal evidence into belief (confirmed), plausibility (possible), and uncertainty (unresolved) masses.</div>', unsafe_allow_html=True)

    belief_records = results["belief_records"]
    assessment = results["combined_assessment"]

    strength = assessment.get("strength", "UNKNOWN")
    strength_color = {"STRONG": "#22c55e", "MODERATE": "#f59e0b", "WEAK": "#ef4444", "INSUFFICIENT": "#5a6a8a"}.get(strength, "#5a6a8a")

    st.markdown(f"""
    <div style="background: var(--bg-card); border: 2px solid {strength_color}; border-radius: 14px;
                padding: 20px; margin-bottom: 20px; text-align: center;">
        <div style="font-size: 0.8rem; color: #5a6a8a; text-transform: uppercase; letter-spacing: 1px;">Overall Evidence Assessment</div>
        <div style="font-size: 1.2rem; font-weight: 700; color: {strength_color}; margin: 8px 0;">{strength} EVIDENCE</div>
        <div style="color: #8896b3; font-size: 0.9rem;">{assessment.get('assessment', '')}</div>
    </div>
    """, unsafe_allow_html=True)

    if belief_records:
        b_df = pd.DataFrame(belief_records)
        attack_beliefs = b_df[b_df["stage"] > 0]

        if len(attack_beliefs) > 0:
            fig_belief = go.Figure()
            fig_belief.add_trace(go.Scatter(
                x=attack_beliefs["window_id"], y=attack_beliefs["plausibility"],
                mode="lines", name="Plausibility (upper bound)",
                line=dict(color="#f59e0b", width=1, dash="dot"), fill=None,
            ))
            fig_belief.add_trace(go.Scatter(
                x=attack_beliefs["window_id"], y=attack_beliefs["belief"],
                mode="lines+markers", name="Belief (confirmed evidence)",
                line=dict(color="#3b82f6", width=2), marker=dict(size=8, color="#3b82f6"),
                fill="tonexty", fillcolor="rgba(59,130,246,0.15)",
            ))
            fig_belief.add_trace(go.Scatter(
                x=attack_beliefs["window_id"], y=attack_beliefs["uncertainty_mass"],
                mode="lines+markers", name="Uncertainty Mass",
                line=dict(color="#ef4444", width=2, dash="dash"), marker=dict(size=6, color="#ef4444"),
            ))
            fig_belief.update_layout(
                title=dict(text="Dempster-Shafer Belief / Plausibility / Uncertainty Bands", font=dict(size=15)),
                xaxis=dict(title="Window ID (Attack Windows Only)", **GRID_STYLE),
                yaxis=dict(title="Mass Value", range=[0, 1.05], **GRID_STYLE),
                **PLOTLY_LAYOUT, height=420,
            )
            st.plotly_chart(fig_belief, use_container_width=True)

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            if len(attack_beliefs) > 0:
                fig_sources = go.Figure()
                fig_sources.add_trace(go.Bar(x=attack_beliefs["window_id"], y=attack_beliefs["ml_belief"],
                                             name="ML Evidence", marker_color="#8b5cf6"))
                fig_sources.add_trace(go.Bar(x=attack_beliefs["window_id"], y=attack_beliefs["llm_belief"],
                                             name="LLM Evidence", marker_color="#06b6d4"))
                fig_sources.add_trace(go.Bar(x=attack_beliefs["window_id"], y=attack_beliefs["signal_belief"],
                                             name="Signal Evidence", marker_color="#f59e0b"))
                fig_sources.update_layout(
                    title=dict(text="Evidence Source Contributions", font=dict(size=14)),
                    xaxis=dict(title="Window ID", **GRID_STYLE),
                    yaxis=dict(title="Belief Mass", **GRID_STYLE),
                    barmode="group", **PLOTLY_LAYOUT, height=350,
                )
                st.plotly_chart(fig_sources, use_container_width=True)

        with col_c2:
            if len(b_df) > 0:
                strength_counts = b_df["evidence_strength"].value_counts()
                fig_strength = go.Figure(data=[go.Pie(
                    labels=strength_counts.index, values=strength_counts.values, hole=0.55,
                    marker=dict(colors=["#22c55e", "#f59e0b", "#ef4444", "#5a6a8a"]),
                    textfont=dict(color="white", size=12),
                )])
                fig_strength.update_layout(title=dict(text="Evidence Strength Distribution", font=dict(size=14)),
                                           **PLOTLY_LAYOUT, height=350)
                st.plotly_chart(fig_strength, use_container_width=True)

    col_d1, col_d2, col_d3, col_d4 = st.columns(4)
    with col_d1:
        st.metric("Avg Belief", f"{assessment.get('overall_belief', 0):.1%}")
    with col_d2:
        st.metric("Avg Plausibility", f"{assessment.get('overall_plausibility', 0):.1%}")
    with col_d3:
        st.metric("Strong Evidence", assessment.get("strong_evidence_count", 0))
    with col_d4:
        st.metric("Weak Evidence", assessment.get("weak_evidence_count", 0))


# ────────────────────────────────────────────
# TAB 7: HISTORY
# ────────────────────────────────────────────
with tab7:
    st.markdown("### 🕰️ Historical Threat Trend Analysis")
    st.markdown('<div class="info-box">Tracks threat escalation/de-escalation across multiple pipeline runs. Each run is persisted to SQLite for longitudinal analysis.</div>', unsafe_allow_html=True)

    history = results["history"]
    trend_data = history.get_trend_data()
    run_count = history.get_run_count()

    st.metric("Total Pipeline Runs", run_count)

    if trend_data["timestamps"]:
        fig_trend = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
            subplot_titles=("Max Kill-Chain Stage Reached", "Belief vs Uncertainty"),
        )
        fig_trend.add_trace(go.Scatter(
            x=list(range(len(trend_data["timestamps"]))), y=trend_data["max_stages"],
            mode="lines+markers", name="Max Stage",
            line=dict(color="#ef4444", width=3),
            marker=dict(size=10, color=[STAGE_COLORS[s] for s in trend_data["max_stages"]]),
        ), row=1, col=1)
        fig_trend.add_trace(go.Scatter(
            x=list(range(len(trend_data["timestamps"]))), y=trend_data["beliefs"],
            mode="lines+markers", name="Belief",
            line=dict(color="#3b82f6", width=2), marker=dict(size=8),
        ), row=2, col=1)
        fig_trend.add_trace(go.Scatter(
            x=list(range(len(trend_data["timestamps"]))), y=trend_data["uncertainties"],
            mode="lines+markers", name="Uncertainty",
            line=dict(color="#f59e0b", width=2, dash="dash"), marker=dict(size=8),
        ), row=2, col=1)
        fig_trend.update_layout(**PLOTLY_LAYOUT, height=500,
                                title=dict(text="Threat Trend Across Pipeline Runs", font=dict(size=15)))
        fig_trend.update_yaxes(**GRID_STYLE)
        st.plotly_chart(fig_trend, use_container_width=True)

        all_runs = history.get_all_runs()
        if all_runs:
            st.markdown("#### 📋 Run History")
            runs_display = pd.DataFrame(all_runs)[
                ["run_id", "timestamp", "total_alerts", "total_windows",
                 "max_stage_reached", "threat_level", "overall_belief",
                 "overall_uncertainty", "resolver_mode"]
            ]
            runs_display["overall_belief"] = runs_display["overall_belief"].round(3)
            runs_display["overall_uncertainty"] = runs_display["overall_uncertainty"].round(3)
            st.dataframe(runs_display, use_container_width=True, hide_index=True)
    else:
        st.info("Run the pipeline multiple times to see trend data here.")


# ==============================================================
# FOOTER
# ==============================================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #5a6a8a; font-size: 0.78rem; padding: 10px 0;">
    <strong style="color: #8896b3;">SOC-AURA 2.0</strong> &mdash; Data-Mining Driven Ransomware Kill-Chain Reasoning System<br>
    Temporal Correlation &bull; ML Cross-Validation &bull; LLM Semantic Reasoning &bull; Dempster-Shafer Uncertainty
</div>
""", unsafe_allow_html=True)
