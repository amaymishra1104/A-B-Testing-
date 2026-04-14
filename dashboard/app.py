"""
dashboard/app.py
================
Interactive Streamlit dashboard for the A/B Testing case study.

Tabs
----
  📊 Overview          — Key metrics, sample sizes, summary table
  🔬 Statistical Test   — Z-test results, p-value, decision
  📈 Visualizations     — All charts, CI plot, distributions
  🔍 Segmentation       — Device / click / session breakdowns
  💼 Business Insights  — Plain-language recommendation

Run with:
    streamlit run dashboard/app.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

from src.metrics           import compute_summary_table
from src.statistical_tests import run_full_test
from src.segmentation      import segment_by, funnel_analysis


# ── Modularity & Validation Functions ─────────────────────────────────────────

def validate_input(df: pd.DataFrame) -> pd.DataFrame:
    """Validate mandatory fields and enforce logical invariants."""
    required_cols = ["user_id", "group", "impressions", "clicks", "conversions"]
    missing = [c for c in required_cols if c not in df.columns]
    
    if missing:
        st.error(f"Validation failed: Missing required columns: {', '.join(missing)}")
        st.stop()
        
    if len(df) == 0:
        st.error("Validation failed: Dataset is empty.")
        st.stop()

    # Enforce numeric invariants uniformly
    if (df["impressions"] < df["clicks"]).any():
        st.error("Validation failed: Impressions cannot be less than clicks.")
        st.stop()

    if (df["clicks"] < df["conversions"]).any():
        st.error("Validation failed: Clicks cannot be less than conversions.")
        st.stop()

    if (df[["impressions", "clicks", "conversions"]] < 0).any().any():
        st.error("Validation failed: Metrics (impressions/clicks/conversions) cannot be negative.")
        st.stop()

    # Group evaluation
    groups = df["group"].unique()
    if len(groups) < 2:
        st.error(f"Validation failed: The 'group' column must have at least 2 unique values. Found: {len(groups)}")
        st.stop()
    elif len(groups) > 2:
        st.warning(f"More than 2 groups detected ({len(groups)}). Only the first two groups ('{groups[0]}' and '{groups[1]}') will be used for A/B testing.")
        # Filter to first 2 groups to preserve binary test parameters
        df = df[df["group"].isin([groups[0], groups[1]])].copy()
        
    return df


def auto_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Dynamically construct categorization buckets if they missing."""
    if "clicks_bucket" not in df.columns and "click_bucket" not in df.columns:
        st.info("💡 Auto-generated 'clicks_bucket' from clicks data.")
        df["clicks_bucket"] = pd.cut(
            df["clicks"],
            bins=[-np.inf, 2, 4, np.inf],
            labels=["low", "medium", "high"]
        )
    elif "click_bucket" in df.columns and "clicks_bucket" not in df.columns:
        df["clicks_bucket"] = df["click_bucket"]

    if "session_duration" in df.columns and "session_bucket" not in df.columns:
        st.info("💡 Auto-generated 'session_bucket' from session duration data.")
        df["session_bucket"] = pd.cut(
            df["session_duration"],
            bins=[-np.inf, 120, 180, np.inf],
            labels=["low", "medium", "high"],
            right=False
        )
        
    if "converted" not in df.columns:
        df["converted"] = (df["conversions"] > 0).astype(int)
    if "ctr" not in df.columns:
        # Avoid division by zero
        df["ctr"] = np.where(df["impressions"] > 0, df["clicks"] / df["impressions"], 0)
        
    return df


def safe_segmentation(df: pd.DataFrame, grp_a_name: str, grp_b_name: str, color_map: dict):
    """Dynamically render the Segmentation Tab using only what data is available."""
    possible_segments = ["device", "clicks_bucket", "session_bucket"]
    available_segments = [col for col in possible_segments if col in df.columns]

    if not available_segments:
        st.warning("No segmentation columns available (missing 'device', 'clicks_bucket', etc.). Skipping segmentation analysis.")
        return

    st.subheader("Conversion Rate by Segment")
    seg_choice = st.selectbox("Choose segment", available_segments)
    
    try:
        seg_df = segment_by(df, seg_choice)
    except Exception as e:
        st.error(f"Could not compute segmentation metrics: {e}")
        return

    # Convert group choices into dynamically assigned lists to feed Plotly
    plot_data = df.groupby([seg_choice, "group"])["converted"].mean().reset_index()
    
    fig_seg = px.bar(
        plot_data, x=seg_choice, y="converted", color="group", barmode="group",
        color_discrete_map=color_map,
        labels={"converted": "Conversion Rate", "group": "Variant"},
        text_auto=".2%", template="plotly_dark", height=430,
    )
    fig_seg.update_traces(textposition="outside")
    fig_seg.update_layout(yaxis_tickformat=".1%")
    st.plotly_chart(fig_seg, use_container_width=True)

    st.subheader("Segment Detail Table")
    fmt_cols = {c: "{:.2%}" for c in seg_df.columns if "conversion" in c or "ctr" in c}
    fmt_cols.update({c: "{:,.0f}" for c in seg_df.columns if c.startswith("n_")})
    fmt_cols["cr_lift_abs"] = "{:+.2%}"
    fmt_cols["cr_lift_pct"] = "{:+.1f}%"
    
    try:
        st.dataframe(
            seg_df.style.format(fmt_cols)
                  .background_gradient(subset=["cr_lift_pct"], cmap="RdYlGn"),
            use_container_width=True,
        )
    except KeyError:
        # Fallback if expected columns aren't produced cleanly by segment_by
        st.dataframe(seg_df, use_container_width=True)

    st.divider()
    st.subheader("Conversion Funnel")
    funnel = funnel_analysis(df)

    fig_funnel = go.Figure()
    stages = ["Total Users", "Total Clicks", "Total Conversions"]
    for _, row in funnel.iterrows():
        grp   = row["group"]
        color = color_map.get(grp, "#888888")
        fig_funnel.add_trace(go.Funnel(
            name=f"Group {grp}",
            y=stages,
            x=[row["users"], row["clicks"], row["conversions"]],
            textposition="inside",
            textinfo="value+percent initial",
            marker_color=color,
        ))
    fig_funnel.update_layout(template="plotly_dark", height=400,
                              title="Conversion Funnel (Users → Clicks → Conversions)")
    st.plotly_chart(fig_funnel, use_container_width=True)


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title   = "A/B Testing Dashboard",
    page_icon    = "🔬",
    layout       = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-label { color: #94a3b8; font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase; }
    .metric-value { color: #f1f5f9; font-size: 2rem; font-weight: 700; margin: 0.25rem 0; }
    .metric-delta { font-size: 0.85rem; font-weight: 600; }
    .metric-delta.positive { color: #22c55e; }
    .metric-delta.neutral  { color: #94a3b8; }

    .sig-badge {
        display:inline-block; padding:0.3rem 1rem; border-radius:20px;
        font-weight:700; font-size:1rem;
    }
    .sig-badge.yes { background:#14532d; color:#4ade80; border:1px solid #166534; }
    .sig-badge.no  { background:#450a0a; color:#f87171; border:1px solid #7f1d1d; }

    .insight-box {
        background: linear-gradient(135deg, #0c4a6e, #164e63);
        border-left: 4px solid #38bdf8;
        border-radius: 8px;
        padding: 1rem 1.4rem;
        margin: 0.5rem 0;
        color: #e0f2fe;
        line-height: 1.7;
    }
    .stTabs [data-baseweb="tab"] { font-size: 0.95rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/ab-testing.png", width=80)
    st.title("A/B Test Explorer")
    st.divider()

    data_source = st.radio("Data source", ["Use sample dataset", "Upload CSV"])
    if data_source == "Upload CSV":
        uploaded = st.file_uploader("Upload cleaned CSV", type=["csv"])
        if uploaded:
            st.info("Using uploaded dataset.")
            try:
                raw_df = pd.read_csv(uploaded)
            except Exception as e:
                st.error(f"Failed to read CSV: {e}")
                st.stop()
        else:
            st.info("Using sample data while no file is uploaded.")
            raw_df = pd.read_csv("data/ab_test_clean.csv") if Path("data/ab_test_clean.csv").exists() else pd.DataFrame()
    else:
        raw_df = pd.read_csv("data/ab_test_clean.csv") if Path("data/ab_test_clean.csv").exists() else pd.DataFrame()
        
    if raw_df.empty:
        st.error("No data available to process. Please generate data or upload a file.")
        st.stop()

    alpha = st.slider("Significance level (α)", 0.01, 0.10, 0.05, 0.01)

    st.divider()
    st.caption("Built with ❤️ using Python & Streamlit")

# ── Execute Safe Pre-Computations ─────────────────────────────────────────────

# 1. Validation 
df = validate_input(raw_df)

# 2. Extract reliable groups
group_names = df["group"].unique()
grp_a_name, grp_b_name = group_names[0], group_names[1]
color_map = {grp_a_name: "#4C72B0", grp_b_name: "#DD8452"}

# 3. Dynamic Feature Generation
df = auto_feature_engineering(df)

# 4. Safe Summary Calculations 
try:
    summary = compute_summary_table(df)
    grp_a_metrics = summary[summary["group"] == grp_a_name].iloc[0]
    grp_b_metrics = summary[summary["group"] == grp_b_name].iloc[0]
except Exception as e:
    st.error(f"Failed to generate core metrics from data provided: {e}")
    st.stop()

# 5. Safe Statistical Operations
z_test_error = None
try:
    results = run_full_test(df)
    zt      = results["z_test"]
    ci_df   = results["confidence_intervals"]
except ValueError as e:
    z_test_error = str(e)
except Exception as e:
    z_test_error = f"Unexpected analytic error: {e}"


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 🔬 A/B Testing & Conversion Analysis")
st.markdown(
    f"Comparing **Variant {grp_a_name}** (control) against "
    f"**Variant {grp_b_name}** (treatment) on conversion rate."
)
st.divider()


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "🔬 Statistical Test",
    "📈 Visualizations",
    "🔍 Segmentation",
    "💼 Business Insights",
])


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Experiment KPIs at a Glance")

    cols = st.columns(4)
    kpis = [
        ("Total Users",       f"{len(df):,}",                            None,      "neutral"),
        (f"Group {grp_a_name} Size", f"{int(grp_a_metrics['total_users']):,}", None,      "neutral"),
        (f"Group {grp_b_name} Size", f"{int(grp_b_metrics['total_users']):,}", None,      "neutral"),
        ("Features skipped?", "Yes" if "session_duration" not in df.columns else "No", None, "neutral"),
    ]
    for col, (label, val, delta, cls) in zip(cols, kpis):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{val}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")

    cols2 = st.columns(4)
    kpis2 = [
        (f"Conv. Rate {grp_a_name}",  f"{grp_a_metrics['conversion_rate']:.2%}", None, "neutral"),
        (f"Conv. Rate {grp_b_name}",  f"{grp_b_metrics['conversion_rate']:.2%}",
         f"{grp_b_metrics['cr_lift_pct']:+.1f}% vs {grp_a_name}", "positive"),
        (f"CTR {grp_a_name}",         f"{grp_a_metrics['avg_ctr']:.2%}",         None, "neutral"),
        (f"CTR {grp_b_name}",         f"{grp_b_metrics['avg_ctr']:.2%}",
         f"{grp_b_metrics['ctr_lift_pct']:+.1f}% vs {grp_a_name}", "positive"),
    ]
    for col, (label, val, delta, cls) in zip(cols2, kpis2):
        with col:
            # We default to neutral if lift missing, but we assume positive/negative logic here roughly
            _cls = "positive" if "+" in str(delta) else ("no" if "-" in str(delta) else "neutral")
            delta_html = (f'<div class="metric-delta {_cls}">{delta}</div>'
                          if delta else "")
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{val}</div>
                {delta_html}
            </div>""", unsafe_allow_html=True)

    st.divider()
    st.subheader("Full Summary Table")
    
    # Check dynamically available metrics output
    display_cols = ["group", "total_users", "total_impressions", "total_clicks",
                    "total_conversions", "conversion_rate", "avg_ctr",
                    "cr_lift_pct", "ctr_lift_pct"]
                    
    if "avg_session_dur" in summary.columns:
        display_cols.insert(5, "avg_session_dur")

    fmt_dict = {
        "conversion_rate": "{:.2%}",
        "avg_ctr":         "{:.2%}",
        "cr_lift_pct":     "{:+.1f}%",
        "ctr_lift_pct":    "{:+.1f}%",
        "total_users":     "{:,.0f}",
        "total_impressions":"{:,.0f}",
        "total_clicks":    "{:,.0f}",
        "total_conversions":"{:,.0f}",
    }
    if "avg_session_dur" in summary.columns:
        fmt_dict["avg_session_dur"] = "{:.1f}s"

    try:
        styled_df = summary[display_cols].style.format(fmt_dict) \
            .background_gradient(subset=["conversion_rate"], cmap="Blues") \
            .background_gradient(subset=["avg_ctr"],         cmap="Oranges")
        st.dataframe(styled_df, use_container_width=True)
    except Exception as e:
        st.warning(f"Styling disabled due to column irregularity. Raw table output:")
        st.dataframe(summary[display_cols], use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — STATISTICAL TEST
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    if z_test_error:
        st.warning(f"Statistical Tests Skipped: {z_test_error}")
    else:
        st.subheader("Hypothesis Test — Two-Proportion Z-Test")
        st.markdown(f"""
        **Null hypothesis (H₀):** Conversion rate of {grp_b_name} ≤ Conversion rate of {grp_a_name}  
        **Alternative (H₁):** Conversion rate of {grp_b_name} > Conversion rate of {grp_a_name} *(one-tailed)*
        """)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Z-Score",  f"{zt['z_score']:+.4f}")
        with c2:
            st.metric("p-value",  f"{zt['p_value']:.6f}")
        with c3:
            sig = zt['p_value'] < alpha
            badge_cls  = "yes" if sig else "no"
            badge_text = "✅ Significant" if sig else "❌ Not Significant"
            st.markdown(
                f'<div style="padding-top:8px">'
                f'<span class="sig-badge {badge_cls}">{badge_text}</span>'
                f'</div>',
                unsafe_allow_html=True
            )

        st.divider()
        st.subheader("95% Wilson Confidence Intervals")

        fig_ci = go.Figure()
        for _, row in ci_df.iterrows():
            grp_key = row["group"]
            color = color_map.get(grp_key, "#cccccc")
            fig_ci.add_trace(go.Scatter(
                x=[grp_key],
                y=[row["conversion_rate"]],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=[row["ci_upper"] - row["conversion_rate"]],
                    arrayminus=[row["conversion_rate"] - row["ci_lower"]],
                    thickness=3, width=15,
                ),
                mode="markers",
                marker=dict(size=16, color=color),
                name=f"Group {grp_key}",
            ))
            
        fig_ci.update_layout(
            title="95% Confidence Intervals for Conversion Rate",
            yaxis_tickformat=".1%",
            yaxis_title="Conversion Rate",
            xaxis_title="Experiment Group",
            template="plotly_dark",
            height=420,
            showlegend=True,
        )
        st.plotly_chart(fig_ci, use_container_width=True)

        st.subheader("CI Details")
        st.dataframe(
            ci_df.style.format({
                "conversion_rate": "{:.4%}",
                "ci_lower":        "{:.4%}",
                "ci_upper":        "{:.4%}",
                "ci_width":        "{:.4%}",
            }),
            use_container_width=True,
        )

        st.divider()
        safe_interp = zt['interpretation'].replace(chr(10), '<br>') \
                        if 'interpretation' in zt else "No clear interpretation available."
        st.markdown(f"""
        <div class="insight-box">
        <strong>Interpretation:</strong><br>
        {safe_interp}
        </div>
        """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — VISUALIZATIONS
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader(f"Conversion Rate — {grp_a_name} vs {grp_b_name}")
    cr_data = df.groupby("group")["converted"].mean().reset_index()
    fig_cr  = px.bar(cr_data, x="group", y="converted",
                     color="group", color_discrete_map=color_map,
                     labels={"converted": "Conversion Rate", "group": "Variant"},
                     text_auto=".2%", template="plotly_dark", height=400)
    fig_cr.update_traces(textposition="outside")
    fig_cr.update_layout(yaxis_tickformat=".1%", showlegend=False)
    st.plotly_chart(fig_cr, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"CTR — {grp_a_name} vs {grp_b_name}")
        ctr_data = df.groupby("group")["ctr"].mean().reset_index()
        fig_ctr = px.bar(ctr_data, x="group", y="ctr",
                         color="group", color_discrete_map=color_map,
                         labels={"ctr":"Avg CTR","group":"Variant"},
                         text_auto=".2%", template="plotly_dark", height=350)
        fig_ctr.update_traces(textposition="outside")
        fig_ctr.update_layout(yaxis_tickformat=".1%", showlegend=False)
        st.plotly_chart(fig_ctr, use_container_width=True)

    with c2:
        st.subheader("Session Duration Distribution")
        if "session_duration" in df.columns:
            fig_sess = px.box(df, x="group", y="session_duration",
                              color="group",
                              color_discrete_map=color_map,
                              labels={"session_duration":"Duration (s)","group":"Variant"},
                              template="plotly_dark", height=350)
            st.plotly_chart(fig_sess, use_container_width=True)
        else:
            st.warning("Session duration data not available in this dataset. Skipping chart.")

    st.subheader("Click Distribution — Histogram")
    if "clicks" in df.columns:
        fig_hist = px.histogram(df, x="clicks", color="group", barmode="overlay",
                                color_discrete_map=color_map,
                                nbins=50, opacity=0.65,
                                labels={"clicks":"Clicks per User","group":"Variant"},
                                template="plotly_dark", height=380)
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.warning("Clicks parameter not found. Skipping click distribution.")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — SEGMENTATION
# ════════════════════════════════════════════════════════════════════════════════
with tab4:
    safe_segmentation(df=df, grp_a_name=grp_a_name, grp_b_name=grp_b_name, color_map=color_map)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 5 — BUSINESS INSIGHTS
# ════════════════════════════════════════════════════════════════════════════════
with tab5:
    if z_test_error:
        st.warning(f"Business insights cannot be confidently generated due to insufficient test criteria: {z_test_error}")
    else:
        cr_a = zt["p_a"]
        cr_b = zt["p_b"]
        abs_lift = cr_b - cr_a
        rel_lift = (abs_lift / cr_a * 100) if cr_a > 0 else 0
        sig = zt["p_value"] < alpha

        st.subheader("Executive Summary")
        badge = ("✅ **Statistically Significant**" if sig else
                 "❌ **Not Statistically Significant**")

        st.markdown(f"""
        <div class="insight-box">
        <strong>🎯 Experiment Verdict: {badge}</strong><br><br>
        Variant {grp_b_name} achieved a conversion rate of
        <strong>{cr_b:.2%}</strong>, compared to <strong>{cr_a:.2%}</strong>
        for the control (Variant {grp_a_name}).<br><br>
        This represents an <strong>absolute lift of {abs_lift:+.2%}</strong>
        and a <strong>relative lift of {rel_lift:+.1f}%</strong>.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")
        st.markdown("#### 🔑 Key Business Findings")

        findings = []
        findings.append(("📈 Conversion Improvement",
             f"Group {grp_b_name} converted at {cr_b:.2%} vs {cr_a:.2%} — a meaningful "
             f"uplift of {abs_lift:.2%} in absolute terms."))
             
        if "ctr_lift_pct" in grp_b_metrics:
            findings.append(("👆 CTR Uplift",
             f"The treatment group drove a {grp_b_metrics['ctr_lift_pct']:+.1f}% "
             f"relative improvement in click-through rate."))
             
        if "device" in df.columns:
            findings.append(("📱 Device Impact",
             "Segmentation options are available to explore variant gain breakdown by device."))
             
        if "session_duration" in df.columns:
            findings.append(("⏱️ Session Engagement",
             "Session duration tracking reveals nuanced time-on-page trends you can view in visualizations."))
             
        findings.append(("🔒 Statistical Confidence",
             f"The result yielded a Z-score of {zt['z_score']:.2f} and a "
             f"p-value of {zt['p_value']:.4f} against α={alpha} threshold."))

        for icon_title, desc in findings:
            st.markdown(f"""
            <div class="insight-box">
            <strong>{icon_title}</strong><br>{desc}
            </div>
            """, unsafe_allow_html=True)

        st.divider()
        st.subheader("💡 Recommendation")
        if sig:
            if rel_lift > 0:
                st.success(
                    f"**Ship Variant {grp_b_name}.** The {rel_lift:.1f}% relative improvement "
                    f"in conversion rate is statistically reliable and practically meaningful."
                )
            else:
                st.error(
                    f"**Variant {grp_b_name} significantly underperformed.** Do NOT ship. "
                    f"Re-evaluate the feature components that caused the drop."
                )
        else:
            st.warning(
                f"**Do not roll out Variant {grp_b_name} yet.** The results "
                "did not clear the significance threshold."
            )

    st.divider()
    st.subheader("📤 Export Configuration")
    st.info("Download dataset currently in memory complete with bucket classifications.")
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label      = "⬇️ Download Clean Dataset (CSV)",
        data       = csv,
        file_name  = "ab_test_active_dataset.csv",
        mime       = "text/csv",
        use_container_width=True,
    )
