"""
visualizations.py
=================
All publication-quality charts for the A/B experiment report.

Charts generated
----------------
1. Conversion rate comparison bar chart (A vs B)
2. CTR comparison bar chart
3. Confidence interval plot (error bar chart)
4. Distribution of clicks per user (KDE + histogram)
5. Conversion rate by device segment (grouped bars)
6. Conversion funnel waterfall chart
7. Heatmap: segment × metric

All charts are saved to the `outputs/` directory as high-DPI PNGs and
optionally returned for embedding in Streamlit.
"""

import matplotlib
matplotlib.use("Agg")   # Non-interactive backend — safe for scripts & CI

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path

# ── Global aesthetics ─────────────────────────────────────────────────────────
PALETTE   = {"A": "#4C72B0", "B": "#DD8452"}   # Blue for A, Amber for B
FONT_SANS = "DejaVu Sans"
OUT_DIR   = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font=FONT_SANS)
plt.rcParams.update({
    "figure.dpi":      150,
    "axes.titlesize":  14,
    "axes.labelsize":  12,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _save(fig: plt.Figure, name: str) -> Path:
    path = OUT_DIR / name
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"[CHART] Saved → {path}")
    return path


# ── 1. Conversion rate comparison ────────────────────────────────────────────

def plot_conversion_rate(df: pd.DataFrame) -> Path:
    cr = df.groupby("group")["converted"].mean().reset_index()
    cr.columns = ["group", "conversion_rate"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(cr["group"], cr["conversion_rate"],
                  color=[PALETTE[g] for g in cr["group"]],
                  width=0.5, edgecolor="white", linewidth=1.5)

    # Value labels
    for bar, val in zip(bars, cr["conversion_rate"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.002,
                f"{val:.2%}", ha="center", va="bottom",
                fontweight="bold", fontsize=12)

    ax.set_title("Conversion Rate: Variant A vs Variant B", fontweight="bold", pad=15)
    ax.set_xlabel("Experiment Group")
    ax.set_ylabel("Conversion Rate")
    ax.set_ylim(0, cr["conversion_rate"].max() * 1.25)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.1%}"))

    # Annotation: lift arrow
    y_a = cr.loc[cr["group"] == "A", "conversion_rate"].values[0]
    y_b = cr.loc[cr["group"] == "B", "conversion_rate"].values[0]
    lift = (y_b - y_a) / y_a * 100
    ax.annotate(
        f"+{lift:.1f}% lift",
        xy=(1, y_b), xytext=(1.35, (y_a + y_b) / 2),
        arrowprops=dict(arrowstyle="->", color="green", lw=1.5),
        color="green", fontsize=11, fontweight="bold"
    )

    fig.tight_layout()
    return _save(fig, "01_conversion_rate.png")


# ── 2. CTR comparison ─────────────────────────────────────────────────────────

def plot_ctr(df: pd.DataFrame) -> Path:
    ctr = df.groupby("group")["ctr"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(ctr["group"], ctr["ctr"],
                  color=[PALETTE[g] for g in ctr["group"]],
                  width=0.5, edgecolor="white", linewidth=1.5)

    for bar, val in zip(bars, ctr["ctr"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.001,
                f"{val:.2%}", ha="center", va="bottom",
                fontweight="bold", fontsize=12)

    ax.set_title("Click-Through Rate: Variant A vs Variant B", fontweight="bold", pad=15)
    ax.set_xlabel("Experiment Group")
    ax.set_ylabel("Click-Through Rate (CTR)")
    ax.set_ylim(0, ctr["ctr"].max() * 1.25)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.1%}"))
    fig.tight_layout()
    return _save(fig, "02_ctr_comparison.png")


# ── 3. Confidence interval plot ───────────────────────────────────────────────

def plot_confidence_intervals(ci_df: pd.DataFrame) -> Path:
    """
    ci_df must have columns: group, conversion_rate, ci_lower, ci_upper.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    for i, row in ci_df.iterrows():
        grp   = row["group"]
        mid   = row["conversion_rate"]
        err_lo = mid - row["ci_lower"]
        err_hi = row["ci_upper"] - mid
        ax.errorbar(i, mid, yerr=[[err_lo], [err_hi]],
                    fmt="o", color=PALETTE[grp],
                    capsize=10, capthick=2, linewidth=2, markersize=10,
                    label=f"Group {grp}")
        ax.text(i + 0.08, mid,
                f"  {mid:.2%}\n  [{row['ci_lower']:.2%}, {row['ci_upper']:.2%}]",
                va="center", fontsize=10, color=PALETTE[grp])

    ax.set_xticks(range(len(ci_df)))
    ax.set_xticklabels([f"Group {g}" for g in ci_df["group"]], fontsize=12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.1%}"))
    ax.set_title("95% Wilson Confidence Intervals — Conversion Rate",
                 fontweight="bold", pad=15)
    ax.set_ylabel("Conversion Rate")
    ax.set_xlim(-0.6, 1.8)
    fig.tight_layout()
    return _save(fig, "03_confidence_intervals.png")


# ── 4. Click distribution ─────────────────────────────────────────────────────

def plot_click_distribution(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    for grp, color in PALETTE.items():
        data = df.loc[df["group"] == grp, "clicks"]
        ax.hist(data, bins=40, alpha=0.55, color=color, label=f"Group {grp}",
                edgecolor="white", linewidth=0.4)

    ax.set_title("Distribution of Clicks per User", fontweight="bold", pad=15)
    ax.set_xlabel("Clicks")
    ax.set_ylabel("Number of Users")
    ax.legend()
    fig.tight_layout()
    return _save(fig, "04_click_distribution.png")


# ── 5. Conversion rate by device ──────────────────────────────────────────────

def plot_device_segment(df: pd.DataFrame) -> Path:
    seg = (
        df.groupby(["device", "group"])["converted"]
          .mean()
          .reset_index()
          .rename(columns={"converted": "conversion_rate"})
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=seg, x="device", y="conversion_rate",
                hue="group", palette=PALETTE, ax=ax,
                edgecolor="white", linewidth=1.2)

    ax.set_title("Conversion Rate by Device — A vs B", fontweight="bold", pad=15)
    ax.set_xlabel("Device Type")
    ax.set_ylabel("Conversion Rate")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.1%}"))
    ax.legend(title="Group")
    fig.tight_layout()
    return _save(fig, "05_device_segment.png")


# ── 6. Funnel waterfall chart ─────────────────────────────────────────────────

def plot_funnel(df: pd.DataFrame) -> Path:
    from src.segmentation import funnel_analysis
    funnel = funnel_analysis(df)

    stages  = ["Users", "Impressions/100", "Clicks", "Conversions"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

    for ax, (_, row) in zip(axes, funnel.iterrows()):
        grp    = row["group"]
        values = [row["users"],
                  row["impressions"] // 100,
                  row["clicks"],
                  row["conversions"]]
        colors = [PALETTE[grp]] * 4
        bars   = ax.barh(stages[::-1], values[::-1], color=colors,
                         edgecolor="white", linewidth=1)
        for bar, val in zip(bars, values[::-1]):
            ax.text(bar.get_width() + max(values) * 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:,}", va="center", fontsize=10)
        ax.set_title(f"Group {grp} — Conversion Funnel",
                     fontweight="bold", color=PALETTE[grp])
        ax.set_xlabel("Count")
        ax.tick_params(axis="y", labelsize=11)

    fig.suptitle("Conversion Funnel: A vs B", fontweight="bold", fontsize=14, y=1.02)
    fig.tight_layout()
    return _save(fig, "06_funnel.png")


# ── 7. Session duration boxplot ────────────────────────────────────────────────

def plot_session_duration(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="group", y="session_duration",
                palette=PALETTE, ax=ax, width=0.4,
                flierprops={"marker": ".", "alpha": 0.3, "markersize": 3})
    ax.set_title("Session Duration Distribution — A vs B",
                 fontweight="bold", pad=15)
    ax.set_xlabel("Experiment Group")
    ax.set_ylabel("Session Duration (seconds)")
    fig.tight_layout()
    return _save(fig, "07_session_duration.png")


# ── Run all charts ────────────────────────────────────────────────────────────

def generate_all_charts(df: pd.DataFrame, ci_df: pd.DataFrame) -> list[Path]:
    """
    Generate and save every chart. Returns list of output file paths.
    """
    paths = [
        plot_conversion_rate(df),
        plot_ctr(df),
        plot_confidence_intervals(ci_df),
        plot_click_distribution(df),
        plot_device_segment(df),
        plot_funnel(df),
        plot_session_duration(df),
    ]
    print(f"\n[INFO] All {len(paths)} charts saved to '{OUT_DIR}/'")
    return paths


if __name__ == "__main__":
    from src.statistical_tests import compute_confidence_intervals
    df     = pd.read_csv("data/ab_test_clean.csv")
    ci_df  = compute_confidence_intervals(df)
    generate_all_charts(df, ci_df)
