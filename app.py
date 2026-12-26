"""Student Performance Prediction System — Streamlit ML Dashboard."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ml_pipeline import (
    DEFAULT_DATA_PATH,
    FEATURE_COLS,
    FEATURE_LABELS,
    GRADE_BG_COLORS,
    GRADE_COLORS,
    GRADE_ORDER,
    GRADE_STATUS,
    GRADE_THRESHOLDS,
    TARGET_CLS,
    TARGET_REG,
    load_bundle,
    load_dataset,
    make_demo_students,
    predict_batch,
    predict_student,
    train_pipeline,
)

# ---------------------------------------------------------------------------
# Page Config & Custom Theme CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Clean page spacing */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.25rem;
    }

    /* Typography helpers */
    .hero-banner {
        background: linear-gradient(135deg, #FFFFFF 0%, #EEF2FF 100%);
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.35rem 1.75rem;
        margin-bottom: 1.25rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin: 0 0 0.2rem 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.94rem;
        color: #475569;
        margin: 0;
    }
    .hero-pill {
        background: #FFFFFF;
        border: 1px solid #C7D2FE;
        color: #3730A3;
        border-radius: 999px;
        padding: 0.4rem 0.9rem;
        font-size: 0.8rem;
        font-weight: 600;
        white-space: nowrap;
    }

    /* Card containers */
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        height: 100%;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .metric-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .metric-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        font-variant-numeric: tabular-nums;
        line-height: 1.15;
    }
    .metric-sub {
        font-size: 0.8rem;
        color: #64748B;
        margin-top: 0.25rem;
    }

    /* Prediction Hero Card */
    .pred-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }
    .pred-score {
        font-size: 2.9rem;
        font-weight: 800;
        color: #0F172A;
        font-variant-numeric: tabular-nums;
        line-height: 1.0;
        letter-spacing: -0.03em;
    }
    .pred-unit {
        font-size: 1.15rem;
        font-weight: 600;
        color: #64748B;
    }
    .grade-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.4rem 0.9rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
        letter-spacing: 0.01em;
    }
    .panel-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.2rem 0;
    }
    .panel-caption {
        font-size: 0.84rem;
        color: #64748B;
        margin: 0 0 0.8rem 0;
    }

    /* Callout box */
    .insight-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #3730A3;
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        font-size: 0.89rem;
        color: #334155;
        line-height: 1.5;
        margin-top: 0.5rem;
    }
    .action-box {
        background: #ECFDF5;
        border: 1px solid #A7F3D0;
        border-left: 4px solid #059669;
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        font-size: 0.89rem;
        color: #065F46;
        line-height: 1.5;
        margin-top: 0.65rem;
    }
    .warn-box {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        font-size: 0.89rem;
        color: #92400E;
        line-height: 1.5;
        margin-top: 0.65rem;
    }

    /* Tabs styling */
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.92rem;
        padding: 0.55rem 1rem;
    }

    /* Grade legend row in sidebar */
    .grade-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.28rem 0;
        font-size: 0.83rem;
        border-bottom: 1px solid #F1F5F9;
    }
    .grade-dot {
        display: inline-block;
        width: 9px;
        height: 9px;
        border-radius: 50%;
        margin-right: 0.45rem;
    }

    /* Subtle bordered card wrapper using Streamlit container */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0 !important;
        border-radius: 14px !important;
        padding: 0.35rem 0.4rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Loaders & Helper Functions
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained ML models...")
def get_default_bundle() -> dict[str, Any]:
    return load_bundle()


@st.cache_data(show_spinner="Loading student dataset...")
def get_default_df() -> pd.DataFrame:
    return load_dataset(DEFAULT_DATA_PATH)


def render_kpi(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="metric-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_style(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color="#1E293B", size=12),
        margin=dict(l=20, r=20, t=36, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11),
        ),
    )
    fig.update_xaxes(gridcolor="#F1F5F9", zerolinecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#F1F5F9", zerolinecolor="#CBD5E1")
    return fig


def df_to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Predictions")
    return buf.getvalue()


def ordinal(n: float) -> str:
    """Format a rounded integer with its proper English ordinal suffix (1st, 2nd, 3rd, 51st)."""
    i = int(round(n))
    if 10 <= (i % 100) <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(i % 10, "th")
    return f"{i}{suffix}"


def fmt_delta(val: float, suffix: str = "") -> str:
    """Format numeric deltas without '-0.0' artifacts."""
    cleaned = 0.0 if abs(val) < 0.05 else val
    return f"{cleaned:+.1f}{suffix}"


def make_gauge_chart(score: float, grade: str) -> go.Figure:
    accent = GRADE_COLORS.get(grade, "#3730A3")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "", "font": {"size": 34, "color": "#0F172A"}, "valueformat": ".1f"},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#94A3B8",
                    "tickvals": [0, 40, 55, 70, 85, 100],
                    "tickfont": {"size": 11, "color": "#475569"},
                },
                "bar": {"color": accent, "thickness": 0.28},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#E2E8F0",
                "steps": [
                    {"range": [0, 40], "color": "#FEE2E2"},
                    {"range": [40, 55], "color": "#FFEDD5"},
                    {"range": [55, 70], "color": "#FEF3C7"},
                    {"range": [70, 85], "color": "#DBEAFE"},
                    {"range": [85, 100], "color": "#D1FAE5"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.85,
                    "value": score,
                },
            },
        )
    )
    fig.update_layout(
        height=205,
        margin=dict(l=32, r=36, t=22, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif"),
    )
    return fig


def make_what_if_chart(
    grid_hours: np.ndarray,
    grid_preds: np.ndarray,
    current_hours: float,
    current_score: float,
) -> go.Figure:
    fig = go.Figure()

    # Subtle shaded grade threshold bands
    band_defs = [
        (0, 40, "rgba(220, 38, 38, 0.05)", "F"),
        (40, 55, "rgba(234, 88, 12, 0.05)", "D"),
        (55, 70, "rgba(217, 119, 6, 0.05)", "C"),
        (70, 85, "rgba(37, 99, 235, 0.05)", "B"),
        (85, 100, "rgba(5, 150, 105, 0.06)", "A"),
    ]
    for y0, y1, color, label in band_defs:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=color, line_width=0)
        fig.add_annotation(
            x=39.6,
            y=(y0 + y1) / 2,
            text=label,
            showarrow=False,
            xanchor="right",
            font=dict(size=11, color=GRADE_COLORS[label], weight="bold"),
        )

    for thresh in [40, 55, 70, 85]:
        fig.add_hline(y=thresh, line_dash="dot", line_color="#CBD5E1", line_width=1)

    fig.add_trace(
        go.Scatter(
            x=grid_hours,
            y=grid_preds,
            mode="lines",
            name="Predicted Score Curve",
            line=dict(color="#3730A3", width=3),
            hovertemplate="Study: %{x:.1f} hrs/wk<br>Predicted Score: %{y:.1f}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[current_hours],
            y=[current_score],
            mode="markers",
            name="Current Student",
            marker=dict(
                size=14,
                color=GRADE_COLORS["A"] if current_score >= 85 else "#3730A3",
                symbol="star",
                line=dict(color="#FFFFFF", width=1.5),
            ),
            hovertemplate="<b>Current Student</b><br>Study: %{x:.1f} hrs/wk<br>Predicted: %{y:.1f}<extra></extra>",
        )
    )

    apply_plotly_style(fig, height=300)
    fig.update_xaxes(title="Weekly Self-Study Hours", range=[0, 40])
    fig.update_yaxes(title="Predicted Total Score", range=[0, 104])
    return fig


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "active_bundle" not in st.session_state:
    st.session_state.active_bundle = get_default_bundle()
if "active_df" not in st.session_state:
    st.session_state.active_df = get_default_df()
if "is_custom_data" not in st.session_state:
    st.session_state.is_custom_data = False

# Preset input defaults
if "inp_study" not in st.session_state:
    st.session_state.inp_study = 15.0
if "inp_att" not in st.session_state:
    st.session_state.inp_att = 85.0
if "inp_part" not in st.session_state:
    st.session_state.inp_part = 6.0


def set_preset(study: float, att: float, part: float) -> None:
    st.session_state.inp_study = study
    st.session_state.inp_att = att
    st.session_state.inp_part = part


bundle: dict[str, Any] = st.session_state.active_bundle
df: pd.DataFrame = st.session_state.active_df

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Model Configuration")
    reg_options = bundle["reg_metrics"]["Model"].tolist()
    cls_options = bundle["cls_metrics"]["Model"].tolist()

    selected_reg = st.selectbox(
        "Regression Model (Total Score)",
        options=reg_options,
        index=0,
        help="Models are ranked by held-out test R² score.",
    )
    reg_row = bundle["reg_metrics"].loc[bundle["reg_metrics"]["Model"] == selected_reg].iloc[0]
    st.caption(
        f"Test R² **{reg_row['R2']:.3f}** · MAE **{reg_row['MAE']:.2f}** · RMSE **{reg_row['RMSE']:.2f}**"
    )

    selected_cls = st.selectbox(
        "Classification Model (Grade)",
        options=cls_options,
        index=0,
        help="Models are ranked by held-out test accuracy.",
    )
    cls_row = bundle["cls_metrics"].loc[bundle["cls_metrics"]["Model"] == selected_cls].iloc[0]
    st.caption(
        f"Test Acc **{cls_row['Accuracy']*100:.1f}%** · Weighted F1 **{cls_row['Weighted F1']:.3f}**"
    )

    st.divider()
    st.markdown("### 📐 Grade Scale")
    legend_html = ""
    for g, lo, hi, color, _, status in GRADE_THRESHOLDS:
        range_str = f"{lo:.0f}–{hi:.0f}" if g != "F" else "< 40"
        legend_html += (
            f'<div class="grade-row">'
            f'<span><span class="grade-dot" style="background:{color};"></span><b>{g}</b> · {status}</span>'
            f'<span style="color:#64748B;font-variant-numeric:tabular-nums;">{range_str}</span>'
            f"</div>"
        )
    st.markdown(legend_html, unsafe_allow_html=True)

    st.divider()
    st.markdown("### 📂 Training Dataset")
    st.caption(
        f"Active: **{bundle['source_name']}**  \n"
        f"{bundle['n_rows']:,} rows ({bundle['n_train']:,} train / {bundle['n_test']:,} test)"
    )

    uploaded_train = st.file_uploader(
        "Retrain with custom .xlsx / .csv",
        type=["xlsx", "xls", "csv"],
        key="custom_train_uploader",
        help=(
            "Required columns: weekly_self_study_hours, attendance_percentage, "
            "class_participation, total_score (optional: grade)."
        ),
    )
    if uploaded_train is not None:
        if st.button("Train Models on Uploaded Data", type="primary", width="stretch"):
            try:
                with st.spinner("Validating data and retraining 10 ML models..."):
                    custom_df = load_dataset(uploaded_train)
                    custom_bundle = train_pipeline(custom_df, source_name=uploaded_train.name)
                st.session_state.active_df = custom_df
                st.session_state.active_bundle = custom_bundle
                st.session_state.is_custom_data = True
                st.success(f"Retrained successfully on {len(custom_df):,} rows!")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not train on file: {exc}")

    if st.session_state.is_custom_data:
        if st.button("Reset to Default Dataset", width="stretch"):
            st.session_state.active_df = get_default_df()
            st.session_state.active_bundle = get_default_bundle()
            st.session_state.is_custom_data = False
            st.rerun()

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <div>
            <div class="hero-title">🎓 Student Performance Prediction System</div>
            <p class="hero-subtitle">
                Predict student exam scores and letter grades using regression & classification models trained on
                self-study hours, attendance, and class participation.
            </p>
        </div>
        <div class="hero-pill">
            {bundle["source_name"]} · {bundle["n_rows"]:,} students
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_batch, tab_models, tab_eda = st.tabs(
    [
        "🎯 Single Predictor",
        "📋 Batch Prediction",
        "📊 Model Performance",
        "🔍 Data Explorer",
    ]
)

# ===========================================================================
# TAB 1: SINGLE STUDENT PREDICTOR
# ===========================================================================
with tab_predict:
    col_in, col_out = st.columns([0.98, 1.72], gap="large")

    with col_in:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Student Profile Inputs</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="panel-caption">Adjust sliders or pick a sample persona to see real-time predictions.</div>',
                unsafe_allow_html=True,
            )

            study_hours = st.slider(
                "Weekly Self-Study Hours",
                min_value=0.0,
                max_value=40.0,
                step=0.5,
                key="inp_study",
                help="Average hours spent studying independently per week.",
            )
            attendance = st.slider(
                "Attendance Percentage (%)",
                min_value=50.0,
                max_value=100.0,
                step=0.5,
                key="inp_att",
                help="Percentage of classes attended during the term.",
            )
            participation = st.slider(
                "Class Participation (0–10)",
                min_value=0.0,
                max_value=10.0,
                step=0.1,
                key="inp_part",
                help="Instructor-rated classroom engagement score.",
            )

            st.markdown("**Quick Personas**")
            p1, p2 = st.columns(2)
            with p1:
                st.button(
                    "Honors",
                    on_click=set_preset,
                    args=(24.0, 94.0, 8.2),
                    width="stretch",
                )
                st.button(
                    "Average",
                    on_click=set_preset,
                    args=(15.0, 85.0, 6.0),
                    width="stretch",
                )
            with p2:
                st.button(
                    "At Risk",
                    on_click=set_preset,
                    args=(4.5, 72.0, 3.5),
                    width="stretch",
                )
                st.button(
                    "High Study",
                    on_click=set_preset,
                    args=(22.0, 62.0, 4.0),
                    width="stretch",
                )

            # Dataset context mini-metrics (non-truncating compact grid)
            st.divider()
            stats = bundle["feature_stats"]
            d_study = study_hours - stats["weekly_self_study_hours"]["mean"]
            d_att = attendance - stats["attendance_percentage"]["mean"]
            d_part = participation - stats["class_participation"]["mean"]
            st.markdown(
                f"""
                <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.5rem;margin-top:0.25rem;">
                    <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:0.5rem 0.55rem;">
                        <div style="font-size:0.7rem;font-weight:600;color:#64748B;text-transform:uppercase;">Study</div>
                        <div style="font-size:1.05rem;font-weight:700;color:#0F172A;font-variant-numeric:tabular-nums;">{study_hours:.1f}h</div>
                        <div style="font-size:0.72rem;color:#475569;font-variant-numeric:tabular-nums;">{fmt_delta(d_study, 'h')} vs avg</div>
                    </div>
                    <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:0.5rem 0.55rem;">
                        <div style="font-size:0.7rem;font-weight:600;color:#64748B;text-transform:uppercase;">Attend.</div>
                        <div style="font-size:1.05rem;font-weight:700;color:#0F172A;font-variant-numeric:tabular-nums;">{attendance:.0f}%</div>
                        <div style="font-size:0.72rem;color:#475569;font-variant-numeric:tabular-nums;">{fmt_delta(d_att, '%')} vs avg</div>
                    </div>
                    <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:0.5rem 0.55rem;">
                        <div style="font-size:0.7rem;font-weight:600;color:#64748B;text-transform:uppercase;">Partic.</div>
                        <div style="font-size:1.05rem;font-weight:700;color:#0F172A;font-variant-numeric:tabular-nums;">{participation:.1f}</div>
                        <div style="font-size:0.72rem;color:#475569;font-variant-numeric:tabular-nums;">{fmt_delta(d_part)} vs avg</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Compute live prediction
    res = predict_student(
        bundle=bundle,
        reg_name=selected_reg,
        cls_name=selected_cls,
        study_hours=study_hours,
        attendance=attendance,
        participation=participation,
    )
    score_grade = res["score_grade"]
    cls_grade = res["cls_grade"]
    g_color = GRADE_COLORS[score_grade]
    g_bg = GRADE_BG_COLORS[score_grade]
    g_status = GRADE_STATUS[score_grade]

    with col_out:
        # Hero prediction summary card
        agree_text = (
            f"Classifier agrees (Grade <b>{cls_grade}</b>)"
            if cls_grade == score_grade
            else f"Classifier predicts Grade <b>{cls_grade}</b> ({res['probs'][cls_grade]*100:.0f}% prob.)"
        )
        st.markdown(
            f"""
            <div class="pred-card">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:0.75rem;">
                    <div>
                        <div class="metric-label" style="margin-bottom:0.25rem;">Predicted Total Score · {selected_reg}</div>
                        <div class="pred-score">{res['pred_score']:.1f}<span class="pred-unit"> / 100</span></div>
                        <div style="font-size:0.86rem;color:#64748B;margin-top:0.35rem;">
                            80% expected interval: <b>{res['low_80']:.1f}–{res['high_80']:.1f}</b> ·
                            Cohort percentile: <b>{ordinal(res['percentile'])}</b>
                        </div>
                    </div>
                    <div style="text-align:right;">
                        <div class="grade-badge" style="color:{g_color};background:{g_bg};border:1px solid {g_color}33;">
                            Grade {score_grade} · {g_status}
                        </div>
                        <div style="font-size:0.82rem;color:#475569;margin-top:0.45rem;">
                            {agree_text}
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Gauge + Grade Probabilities side by side
        g_col, p_col = st.columns([1.12, 1.0], gap="medium")
        with g_col:
            with st.container(border=True):
                st.markdown('<div class="panel-title">Score Gauge</div>', unsafe_allow_html=True)
                st.plotly_chart(
                    make_gauge_chart(res["pred_score"], score_grade),
                    width="stretch",
                    config={"displayModeBar": False},
                )
                st.markdown(
                    f'<div style="text-align:center;font-size:0.8rem;color:#475569;margin-top:-0.5rem;padding-bottom:0.3rem;">'
                    f'80% expected range: <b>{res["low_80"]:.1f} – {res["high_80"]:.1f}</b></div>',
                    unsafe_allow_html=True,
                )

        with p_col:
            with st.container(border=True):
                st.markdown(
                    '<div class="panel-title">Grade Probability Distribution</div>',
                    unsafe_allow_html=True,
                )
                prob_df = pd.DataFrame(
                    {
                        "Grade": GRADE_ORDER,
                        "Probability": [res["probs"][g] * 100.0 for g in GRADE_ORDER],
                    }
                )
                prob_fig = go.Figure(
                    go.Bar(
                        x=prob_df["Probability"],
                        y=prob_df["Grade"],
                        orientation="h",
                        marker_color=[GRADE_COLORS[g] for g in prob_df["Grade"]],
                        text=[f"{v:.1f}%" for v in prob_df["Probability"]],
                        textposition="outside",
                        hovertemplate="Grade %{y}: %{x:.1f}%<extra></extra>",
                    )
                )
                apply_plotly_style(prob_fig, height=230)
                prob_fig.update_layout(margin=dict(l=16, r=42, t=12, b=24), showlegend=False)
                prob_fig.update_xaxes(range=[0, 114], title="Probability (%)")
                prob_fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(GRADE_ORDER)))
                st.plotly_chart(prob_fig, width="stretch", config={"displayModeBar": False})

        # Actionable Recommendation Callout
        if res["score_grade"] == "A":
            st.markdown(
                f"""
                <div class="action-box">
                    <b>On Track for Distinction (Grade A):</b> At <b>{study_hours:.1f} hrs/week</b> of self-study,
                    this student is predicted to score comfortably in the Grade A band (≥ 85.0).
                    Maintaining consistent weekly study habits keeps them in the top tier of the cohort.
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif res["hours_for_next"] is not None:
            delta_h = res["hours_for_next"] - study_hours
            box_cls = "warn-box" if score_grade in {"D", "F"} else "insight-box"
            st.markdown(
                f"""
                <div class="{box_cls}">
                    <b>Actionable Next Step:</b> Holding attendance and participation constant, increasing weekly
                    self-study by <b>+{delta_h:.1f} hrs/week</b> (to ~<b>{res['hours_for_next']:.1f} hrs/week</b>)
                    is projected by <i>{selected_reg}</i> to move this student into <b>Grade {res['next_grade']}</b>.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="warn-box">
                    <b>Model Note:</b> Under <i>{selected_reg}</i>, adjusting study hours alone up to 40 hrs/week
                    doesn't cross the next grade cutoff with these inputs. Try checking the What-If curve below
                    or comparing with <i>Gradient Boosting</i> / <i>Polynomial Ridge (deg 2)</i>.
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Full-width What-If Sensitivity Curve
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            '<div class="panel-title">What-If Analysis: Impact of Weekly Self-Study Hours</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="panel-caption">Projected total score across 0–40 study hours/week holding attendance at <b>{attendance:.1f}%</b> and participation at <b>{participation:.1f}/10</b>.</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            make_what_if_chart(res["grid_hours"], res["grid_preds"], study_hours, res["pred_score"]),
            width="stretch",
            config={"displayModeBar": False},
        )


# ===========================================================================
# TAB 2: BATCH PREDICTION
# ===========================================================================
with tab_batch:
    with st.container(border=True):
        st.markdown('<div class="panel-title">Score Multiple Students at Once</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-caption">Upload an Excel or CSV file with columns <code>weekly_self_study_hours</code>, '
            '<code>attendance_percentage</code>, and <code>class_participation</code> (optional <code>student_id</code>).</div>',
            unsafe_allow_html=True,
        )

        b_left, b_mid, b_right = st.columns([2.2, 1.0, 1.0])
        with b_left:
            batch_file = st.file_uploader(
                "Upload batch file (.csv or .xlsx)",
                type=["csv", "xlsx", "xls"],
                key="batch_uploader",
                label_visibility="collapsed",
            )
        with b_mid:
            if st.button("Load 25 Demo Students", type="primary", width="stretch"):
                st.session_state.batch_df = make_demo_students()
                st.session_state.batch_source = "25 Demo Students"
        with b_right:
            template_df = make_demo_students().head(5)
            st.download_button(
                "Download Template",
                data=template_df.to_csv(index=False).encode("utf-8"),
                file_name="student_batch_template.csv",
                mime="text/csv",
                width="stretch",
            )

    if batch_file is not None:
        try:
            raw_batch = (
                pd.read_csv(batch_file)
                if batch_file.name.lower().endswith(".csv")
                else pd.read_excel(batch_file)
            )
            st.session_state.batch_df = raw_batch
            st.session_state.batch_source = batch_file.name
        except Exception as exc:
            st.error(f"Failed to read uploaded file: {exc}")

    if "batch_df" in st.session_state:
        try:
            scored = predict_batch(
                bundle=bundle,
                reg_name=selected_reg,
                cls_name=selected_cls,
                df_input=st.session_state.batch_df,
            )

            # Summary KPIs
            avg_score = scored["predicted_score"].mean()
            pct_a = (scored["grade_from_score"] == "A").mean() * 100
            n_risk = int((scored["risk_level"] == "High Risk").sum())
            pct_risk = n_risk / len(scored) * 100

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi("Students Scored", f"{len(scored):,}", st.session_state.get("batch_source", ""))
            with k2:
                render_kpi("Avg Predicted Score", f"{avg_score:.1f}", f"Using {selected_reg}")
            with k3:
                render_kpi("Projected Grade A", f"{pct_a:.1f}%", f"{int((scored['grade_from_score']=='A').sum())} students")
            with k4:
                render_kpi("High Risk (< 55)", f"{n_risk}", f"{pct_risk:.1f}% of cohort")

            st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

            with st.container(border=True):
                st.markdown('<div class="panel-title">Predicted Grade Breakdown</div>', unsafe_allow_html=True)
                g_counts = (
                    scored["grade_from_score"]
                    .value_counts()
                    .reindex(GRADE_ORDER, fill_value=0)
                    .reset_index()
                )
                g_counts.columns = ["Grade", "Count"]
                fig_bg = go.Figure(
                    go.Bar(
                        x=g_counts["Grade"],
                        y=g_counts["Count"],
                        marker_color=[GRADE_COLORS[g] for g in g_counts["Grade"]],
                        text=g_counts["Count"],
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
                apply_plotly_style(fig_bg, height=230)
                fig_bg.update_layout(showlegend=False, margin=dict(l=20, r=20, t=28, b=16))
                max_cnt = max(int(g_counts["Count"].max()), 1)
                fig_bg.update_yaxes(title="Students", range=[0, max_cnt * 1.22])
                st.plotly_chart(fig_bg, width="stretch", config={"displayModeBar": False})

            with st.container(border=True):
                rf_l, rf_r = st.columns([1.4, 1.0])
                with rf_l:
                    st.markdown('<div class="panel-title">Scored Roster</div>', unsafe_allow_html=True)
                    st.markdown('<div class="panel-caption">All scored students with model confidence and risk flags.</div>', unsafe_allow_html=True)
                with rf_r:
                    risk_filter = st.multiselect(
                        "Filter by Risk Level",
                        options=["On Track", "Watch", "High Risk"],
                        default=["On Track", "Watch", "High Risk"],
                        key="batch_risk_filter",
                        label_visibility="collapsed",
                    )
                filtered_scored = scored[scored["risk_level"].isin(risk_filter)]

                st.dataframe(
                    filtered_scored,
                    width="stretch",
                    height=310,
                    hide_index=True,
                    column_config={
                        "predicted_score": st.column_config.ProgressColumn(
                            "Pred. Score", min_value=0, max_value=100, format="%.1f"
                        ),
                        "cls_confidence_pct": st.column_config.NumberColumn(
                            "Cls. Conf.", format="%.1f%%"
                        ),
                        "weekly_self_study_hours": st.column_config.NumberColumn(
                            "Study (hrs)", format="%.1f"
                        ),
                        "attendance_percentage": st.column_config.NumberColumn(
                            "Attend. (%)", format="%.1f"
                        ),
                        "class_participation": st.column_config.NumberColumn(
                            "Partic.", format="%.1f"
                        ),
                        "grade_from_score": st.column_config.TextColumn("Score Grade"),
                        "predicted_grade_cls": st.column_config.TextColumn("Cls. Grade"),
                        "risk_level": st.column_config.TextColumn("Risk Level"),
                    },
                )

            dl1, dl2, _ = st.columns([1, 1, 2.5])
            with dl1:
                st.download_button(
                    "⬇️ Download CSV",
                    data=filtered_scored.to_csv(index=False).encode("utf-8"),
                    file_name="student_predictions.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with dl2:
                st.download_button(
                    "⬇️ Download Excel",
                    data=df_to_excel_bytes(filtered_scored),
                    file_name="student_predictions.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    width="stretch",
                )
        except Exception as exc:
            st.error(f"Batch prediction error: {exc}")
    else:
        st.info("Upload a student roster above or click **Load 25 Demo Students** to preview batch scoring.")


# ===========================================================================
# TAB 3: MODEL PERFORMANCE & DIAGNOSTICS
# ===========================================================================
with tab_models:
    study_only = bundle["study_only_metrics"]
    best_reg_row = bundle["reg_metrics"].iloc[0]
    best_cls_row = bundle["cls_metrics"].iloc[0]

    mk1, mk2, mk3, mk4 = st.columns(4)
    with mk1:
        render_kpi("Best Regressor", f"R² {best_reg_row['R2']:.3f}", str(best_reg_row["Model"]))
    with mk2:
        render_kpi("Best Error (MAE)", f"{best_reg_row['MAE']:.2f} pts", f"RMSE {best_reg_row['RMSE']:.2f} pts")
    with mk3:
        render_kpi(
            "Best Classifier",
            f"{best_cls_row['Accuracy']*100:.1f}%",
            str(best_cls_row["Model"]),
        )
    with mk4:
        render_kpi(
            "Evaluation Split",
            f"{int((1-bundle['test_size'])*100)} / {int(bundle['test_size']*100)}",
            f"5-fold CV · {bundle['n_test']:,} test rows",
        )

    st.markdown(
        f"""
        <div class="insight-box">
            <b>Key Data Science Finding:</b> Using <code>weekly_self_study_hours</code> <i>alone</i> with Gradient Boosting achieves
            <b>R² = {study_only['R2']:.3f}</b> (RMSE {study_only['RMSE']:.2f}), virtually matching all three features combined.
            In this dataset, <code>attendance_percentage</code> (r = {bundle['correlations'].loc['attendance_percentage', TARGET_REG]:+.3f}) and
            <code>class_participation</code> (r = {bundle['correlations'].loc['class_participation', TARGET_REG]:+.3f}) carry very weak predictive signal.
            Also note that <b>{bundle['pct_perfect']:.1f}%</b> of students hit the score ceiling of <b>100.0</b>, and
            Grade <b>F</b> accounts for only <b>{bundle['grade_counts']['F']}</b> records ({bundle['grade_counts']['F']/bundle['n_rows']*100:.1f}%),
            which lowers Macro F1 relative to Accuracy.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # Leaderboards (full-width cards so every metric column fits cleanly without clipping)
    with st.container(border=True):
        st.markdown('<div class="panel-title">Regression Leaderboard (Predicting Total Score)</div>', unsafe_allow_html=True)
        reg_tbl = bundle["reg_metrics"].copy()
        st.dataframe(
            reg_tbl,
            width="stretch",
            hide_index=True,
            column_config={
                "R2": st.column_config.NumberColumn("Test R²", format="%.4f"),
                "CV R2 Mean": st.column_config.NumberColumn("5-Fold CV R²", format="%.4f"),
                "CV R2 Std": st.column_config.NumberColumn("CV Std", format="%.4f"),
                "MAE": st.column_config.NumberColumn("MAE (pts)", format="%.2f"),
                "RMSE": st.column_config.NumberColumn("RMSE (pts)", format="%.2f"),
            },
        )

    with st.container(border=True):
        st.markdown(
            f'<div class="panel-title">Classification Leaderboard ({bundle["cv_cls_folds"]}-Fold Stratified CV)</div>',
            unsafe_allow_html=True,
        )
        cls_tbl = bundle["cls_metrics"].copy()
        cls_tbl["Accuracy"] = cls_tbl["Accuracy"] * 100
        cls_tbl["CV Acc Mean"] = cls_tbl["CV Acc Mean"] * 100
        cls_tbl["CV Acc Std"] = cls_tbl["CV Acc Std"] * 100
        st.dataframe(
            cls_tbl,
            width="stretch",
            hide_index=True,
            column_config={
                "Accuracy": st.column_config.NumberColumn("Test Acc", format="%.2f%%"),
                "CV Acc Mean": st.column_config.NumberColumn("CV Acc", format="%.2f%%"),
                "CV Acc Std": st.column_config.NumberColumn("CV Std", format="%.2f%%"),
                "Macro F1": st.column_config.NumberColumn("Macro F1", format="%.4f"),
                "Weighted F1": st.column_config.NumberColumn("Weighted F1", format="%.4f"),
            },
        )

    # Diagnostic Plots for Currently Selected Models
    r_diag = bundle["reg_diagnostics"][selected_reg]
    c_diag = bundle["cls_diagnostics"][selected_cls]

    d1, d2 = st.columns(2, gap="medium")
    with d1:
        with st.container(border=True):
            st.markdown(f'<div class="panel-title">Actual vs Predicted · {selected_reg}</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-caption">Notice the horizontal ceiling cluster where actual scores cap at 100.</div>', unsafe_allow_html=True)
            y_true = r_diag["y_true"]
            y_pred = r_diag["y_pred"]
            # Sample lightly if very large dataset for fast browser rendering
            if len(y_true) > 1500:
                idx = np.linspace(0, len(y_true) - 1, 1500, dtype=int)
                yt_plot, yp_plot = y_true[idx], y_pred[idx]
            else:
                yt_plot, yp_plot = y_true, y_pred

            fig_avp = go.Figure()
            fig_avp.add_trace(
                go.Scattergl(
                    x=yt_plot,
                    y=yp_plot,
                    mode="markers",
                    name="Test Students",
                    marker=dict(color="#3730A3", opacity=0.35, size=5),
                    hovertemplate="Actual: %{x:.1f}<br>Predicted: %{y:.1f}<extra></extra>",
                )
            )
            fig_avp.add_trace(
                go.Scatter(
                    x=[0, 100],
                    y=[0, 100],
                    mode="lines",
                    name="Ideal (y = x)",
                    line=dict(color="#DC2626", dash="dash", width=2),
                )
            )
            apply_plotly_style(fig_avp, height=310)
            fig_avp.update_xaxes(title="Actual Total Score", range=[0, 104])
            fig_avp.update_yaxes(title="Predicted Total Score", range=[0, 104])
            st.plotly_chart(fig_avp, width="stretch", config={"displayModeBar": False})

    with d2:
        with st.container(border=True):
            st.markdown(f'<div class="panel-title">Residual Distribution · {selected_reg}</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-caption">Prediction error (Actual − Predicted). Centered near zero indicates unbiased fit.</div>', unsafe_allow_html=True)
            fig_res = go.Figure(
                go.Histogram(
                    x=r_diag["residuals"],
                    nbinsx=38,
                    marker_color="#4F46E5",
                    opacity=0.82,
                    hovertemplate="Error: %{x:.1f}<br>Count: %{y}<extra></extra>",
                )
            )
            fig_res.add_vline(x=0, line_dash="dash", line_color="#0F172A", line_width=1.5)
            apply_plotly_style(fig_res, height=310)
            fig_res.update_xaxes(title="Residual (Actual − Predicted)")
            fig_res.update_yaxes(title="Count")
            st.plotly_chart(fig_res, width="stretch", config={"displayModeBar": False})

    d3, d4 = st.columns(2, gap="medium")
    with d3:
        with st.container(border=True):
            st.markdown(f'<div class="panel-title">Confusion Matrix · {selected_cls}</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-caption">Counts on held-out test set (rows = actual, columns = predicted).</div>', unsafe_allow_html=True)
            labels = c_diag["labels"]
            cm = c_diag["confusion_matrix"]
            fig_cm = go.Figure(
                go.Heatmap(
                    z=cm,
                    x=labels,
                    y=labels,
                    colorscale="Blues",
                    text=cm,
                    texttemplate="%{text}",
                    hovertemplate="Actual %{y} → Pred %{x}: %{z}<extra></extra>",
                    showscale=False,
                )
            )
            apply_plotly_style(fig_cm, height=300)
            fig_cm.update_xaxes(title="Predicted Grade")
            fig_cm.update_yaxes(title="Actual Grade", autorange="reversed")
            st.plotly_chart(fig_cm, width="stretch", config={"displayModeBar": False})

    with d4:
        with st.container(border=True):
            st.markdown('<div class="panel-title">Permutation Feature Importance</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-caption">Drop in test metric when each feature is randomly shuffled (higher = more important).</div>', unsafe_allow_html=True)
            imp_r = r_diag["importances"]
            imp_c = c_diag["importances"]
            labels_human = [FEATURE_LABELS[c] for c in FEATURE_COLS]
            fig_imp = go.Figure()
            fig_imp.add_trace(
                go.Bar(
                    name=f"Reg (R² drop)",
                    x=[imp_r[c] for c in FEATURE_COLS],
                    y=labels_human,
                    orientation="h",
                    marker_color="#3730A3",
                )
            )
            fig_imp.add_trace(
                go.Bar(
                    name=f"Cls (Acc drop)",
                    x=[imp_c[c] for c in FEATURE_COLS],
                    y=labels_human,
                    orientation="h",
                    marker_color="#0EA5E9",
                )
            )
            apply_plotly_style(fig_imp, height=300)
            fig_imp.update_layout(barmode="group", margin=dict(l=20, r=28, t=36, b=24))
            fig_imp.update_xaxes(title="Performance Drop (on shuffle)")
            fig_imp.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_imp, width="stretch", config={"displayModeBar": False})


# ===========================================================================
# TAB 4: DATA EXPLORER
# ===========================================================================
with tab_eda:
    with st.container(border=True):
        f1, f2, f3 = st.columns([1.6, 1.0, 1.0])
        with f1:
            present_g = [g for g in GRADE_ORDER if g in df[TARGET_CLS].unique()]
            sel_grades = st.multiselect("Filter Grades", options=present_g, default=present_g)
        with f2:
            sh_min, sh_max = float(df["weekly_self_study_hours"].min()), float(df["weekly_self_study_hours"].max())
            sh_range = st.slider("Study Hours Range", sh_min, sh_max, (sh_min, sh_max))
        with f3:
            at_min, at_max = float(df["attendance_percentage"].min()), float(df["attendance_percentage"].max())
            at_range = st.slider("Attendance Range (%)", at_min, at_max, (at_min, at_max))

    fdf = df[
        df[TARGET_CLS].isin(sel_grades)
        & df["weekly_self_study_hours"].between(sh_range[0], sh_range[1])
        & df["attendance_percentage"].between(at_range[0], at_range[1])
    ].copy()

    if fdf.empty:
        st.warning("No students match the selected filters. Widen the ranges above.")
    else:
        ek1, ek2, ek3, ek4 = st.columns(4)
        with ek1:
            render_kpi("Filtered Students", f"{len(fdf):,}", f"{len(fdf)/len(df)*100:.1f}% of dataset")
        with ek2:
            render_kpi("Mean Score", f"{fdf[TARGET_REG].mean():.1f}", f"Median {fdf[TARGET_REG].median():.1f}")
        with ek3:
            render_kpi("Avg Study Hours", f"{fdf['weekly_self_study_hours'].mean():.1f} h", "Per week")
        with ek4:
            pct_100 = (fdf[TARGET_REG] == 100.0).mean() * 100
            render_kpi("Perfect Scores (100)", f"{pct_100:.1f}%", f"{int((fdf[TARGET_REG]==100).sum()):,} students")

        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

        e1, e2 = st.columns([1.45, 1.0], gap="medium")
        with e1:
            with st.container(border=True):
                st.markdown('<div class="panel-title">Study Hours vs. Total Score</div>', unsafe_allow_html=True)
                st.markdown('<div class="panel-caption">Clear positive trend that plateaus near 25–30 hours/week due to the 100-point cap.</div>', unsafe_allow_html=True)
                plot_df = fdf.sample(min(2000, len(fdf)), random_state=42) if len(fdf) > 2000 else fdf
                fig_sc = px.scatter(
                    plot_df,
                    x="weekly_self_study_hours",
                    y=TARGET_REG,
                    color=TARGET_CLS,
                    category_orders={TARGET_CLS: GRADE_ORDER},
                    color_discrete_map=GRADE_COLORS,
                    opacity=0.55,
                    labels={
                        "weekly_self_study_hours": "Weekly Self-Study Hours",
                        TARGET_REG: "Total Score",
                        TARGET_CLS: "Grade",
                    },
                )
                fig_sc.update_traces(marker=dict(size=5))
                apply_plotly_style(fig_sc, height=320)
                st.plotly_chart(fig_sc, width="stretch", config={"displayModeBar": False})

        with e2:
            with st.container(border=True):
                st.markdown('<div class="panel-title">Grade Distribution</div>', unsafe_allow_html=True)
                st.markdown('<div class="panel-caption">Count of students in each grade band.</div>', unsafe_allow_html=True)
                gd = fdf[TARGET_CLS].value_counts().reindex(GRADE_ORDER, fill_value=0).reset_index()
                gd.columns = ["Grade", "Count"]
                fig_gd = go.Figure(
                    go.Bar(
                        x=gd["Grade"],
                        y=gd["Count"],
                        marker_color=[GRADE_COLORS[g] for g in gd["Grade"]],
                        text=gd["Count"],
                        textposition="outside",
                    )
                )
                apply_plotly_style(fig_gd, height=320)
                fig_gd.update_layout(showlegend=False)
                fig_gd.update_yaxes(title="Students", rangemode="tozero")
                st.plotly_chart(fig_gd, width="stretch", config={"displayModeBar": False})

        e3, e4 = st.columns([1.05, 1.4], gap="medium")
        with e3:
            with st.container(border=True):
                st.markdown('<div class="panel-title">Feature Correlation Matrix</div>', unsafe_allow_html=True)
                corr_cols = FEATURE_COLS + [TARGET_REG]
                corr = fdf[corr_cols].corr().round(3)
                nice_names = ["Study Hours", "Attendance", "Participation", "Total Score"]
                fig_corr = go.Figure(
                    go.Heatmap(
                        z=corr.to_numpy(),
                        x=nice_names,
                        y=nice_names,
                        zmin=-1,
                        zmax=1,
                        colorscale="RdBu",
                        text=corr.to_numpy(),
                        texttemplate="%{text:.2f}",
                        hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
                        showscale=True,
                    )
                )
                apply_plotly_style(fig_corr, height=318)
                fig_corr.update_layout(margin=dict(l=20, r=20, t=18, b=24))
                fig_corr.update_yaxes(autorange="reversed")
                st.plotly_chart(fig_corr, width="stretch", config={"displayModeBar": False})

        with e4:
            with st.container(border=True):
                st.markdown('<div class="panel-title">Feature Distribution by Grade</div>', unsafe_allow_html=True)
                box_feat = st.selectbox(
                    "Select Feature",
                    options=FEATURE_COLS,
                    format_func=lambda c: FEATURE_LABELS[c],
                    label_visibility="collapsed",
                )
                fig_box = px.box(
                    fdf,
                    x=TARGET_CLS,
                    y=box_feat,
                    color=TARGET_CLS,
                    category_orders={TARGET_CLS: GRADE_ORDER},
                    color_discrete_map=GRADE_COLORS,
                    labels={TARGET_CLS: "Grade", box_feat: FEATURE_LABELS[box_feat]},
                )
                apply_plotly_style(fig_box, height=265)
                fig_box.update_layout(showlegend=False, margin=dict(l=20, r=20, t=12, b=24))
                st.plotly_chart(fig_box, width="stretch", config={"displayModeBar": False})

        with st.container(border=True):
            hd1, hd2 = st.columns([3, 1])
            with hd1:
                st.markdown('<div class="panel-title">Dataset Preview</div>', unsafe_allow_html=True)
            with hd2:
                st.download_button(
                    "⬇️ Export Filtered CSV",
                    data=fdf.to_csv(index=False).encode("utf-8"),
                    file_name="filtered_student_data.csv",
                    mime="text/csv",
                    width="stretch",
                )
            st.dataframe(fdf.head(250), width="stretch", height=280, hide_index=True)
