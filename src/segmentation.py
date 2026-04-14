"""
segmentation.py
===============
Segment the A/B experiment participants to uncover which sub-populations
drive the most lift and whether the treatment effect is consistent.

Segments analysed
-----------------
1. Device type (mobile / desktop / tablet).
2. Click intensity bucket (0, 1–5, 6–15, 16–30, 30+).
3. Session duration bucket (<1min … 5min+).
4. Conversion funnel drop-off stage analysis.
"""

import pandas as pd
import numpy as np
from scipy import stats


def segment_by(df: pd.DataFrame, segment_col: str) -> pd.DataFrame:
    """
    Compute conversion rate, CTR, and sample size per (group × segment) cell.

    Returns a wide-format DataFrame with A and B side-by-side plus lift.
    """
    agg = (
        df.groupby(["group", segment_col])
        .agg(
            n             = ("user_id",    "nunique"),
            conversions   = ("converted",  "sum"),
            total_clicks  = ("clicks",     "sum"),
            total_impr    = ("impressions","sum"),
        )
        .assign(
            conversion_rate = lambda x: (x["conversions"] / x["n"]).round(4),
            ctr             = lambda x: (x["total_clicks"]  / x["total_impr"]).round(4),
        )
        .reset_index()
    )

    # Pivot so A and B are columns
    wide = agg.pivot(index=segment_col, columns="group",
                     values=["n", "conversion_rate", "ctr"])
    wide.columns = ["_".join(c).strip() for c in wide.columns]
    wide = wide.reset_index()

    # Lift in conversion rate
    wide["cr_lift_abs"] = (wide["conversion_rate_B"] - wide["conversion_rate_A"]).round(4)
    wide["cr_lift_pct"] = (
        (wide["conversion_rate_B"] - wide["conversion_rate_A"])
        / wide["conversion_rate_A"] * 100
    ).round(1)
    return wide


def funnel_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute a 3-stage conversion funnel: Impressions → Clicks → Conversions.

    Shows both raw totals and step-to-step drop-off rates per group.
    """
    rows = []
    for grp, gdf in df.groupby("group"):
        total_users  = len(gdf)
        impr         = gdf["impressions"].sum()
        clicks       = gdf["clicks"].sum()
        conversions  = gdf["conversions"].sum()
        rows.append({
            "group":             grp,
            "users":             total_users,
            "impressions":       impr,
            "clicks":            clicks,
            "conversions":       conversions,
            "impr_per_user":     round(impr / total_users, 1),
            "ctr":               round(clicks / impr, 4),
            "click_to_conv":     round(conversions / clicks if clicks else 0, 4),
            "overall_conv_rate": round(conversions / total_users, 4),
        })
    return pd.DataFrame(rows)


def chi_square_segment_test(df: pd.DataFrame, segment_col: str) -> pd.DataFrame:
    """
    For each segment level, run a chi-square test of independence between
    group membership and conversion outcome.

    Returns a DataFrame with p-values and significance flags.
    """
    results = []
    for level, sub in df.groupby(segment_col):
        contingency = pd.crosstab(sub["group"], sub["converted"])
        if contingency.shape == (2, 2):
            chi2, p, _, _ = stats.chi2_contingency(contingency)
        else:
            chi2, p = np.nan, np.nan
        results.append({
            segment_col:    level,
            "chi2":         round(chi2, 4) if not np.isnan(chi2) else None,
            "p_value":      round(p, 6) if not np.isnan(p) else None,
            "significant":  (p < 0.05) if not np.isnan(p) else None,
        })
    return pd.DataFrame(results)


def print_segmentation_report(df: pd.DataFrame) -> None:
    """Print formatted segmentation tables to stdout."""
    print("\n" + "=" * 65)
    print("  SEGMENTATION ANALYSIS")
    print("=" * 65)

    for col, label in [
        ("device",       "By Device"),
        ("clicks_bucket","By Click Intensity"),
        ("session_bucket","By Session Duration"),
    ]:
        print(f"\n── {label} ──")
        wide = segment_by(df, col)
        print(wide.to_string(index=False))

    print("\n── Conversion Funnel ──")
    print(funnel_analysis(df).to_string(index=False))

    print("\n── Chi-Square Test by Device ──")
    print(chi_square_segment_test(df, "device").to_string(index=False))
    print("=" * 65)


if __name__ == "__main__":
    df = pd.read_csv("data/ab_test_clean.csv")
    print_segmentation_report(df)
