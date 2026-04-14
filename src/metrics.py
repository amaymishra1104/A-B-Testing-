"""
metrics.py
==========
Compute all primary KPIs for the A/B experiment.

Metrics
-------
- Conversion Rate  : proportion of users who converted (≥1 conversion).
- Click-Through Rate (CTR): clicks / impressions per user, then averaged.
- Summary statistics table for both groups.
"""

import pandas as pd
import numpy as np


def compute_conversion_rate(df: pd.DataFrame) -> pd.Series:
    """
    Conversion Rate = (# users with ≥1 conversion) / (total users in group).

    Returns a Series indexed by group ["A", "B"].
    """
    return df.groupby("group")["converted"].mean().rename("conversion_rate")


def compute_ctr(df: pd.DataFrame) -> pd.Series:
    """
    CTR = mean of (clicks / impressions) per user, grouped by experiment arm.

    Taking the user-level ratio (then averaging) is more robust than
    aggregate clicks / aggregate impressions because it prevents high-volume
    users from dominating the metric.
    """
    return df.groupby("group")["ctr"].mean().rename("avg_ctr")


def compute_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a comprehensive summary table for the experiment report.

    Returns
    -------
    pd.DataFrame : one row per group with all key metrics.
    """
    conv_rate = compute_conversion_rate(df)
    avg_ctr   = compute_ctr(df)

    agg_dict = {
        "user_id": "nunique",
        "impressions": "sum",
        "clicks": "sum",
        "conversions": "sum"
    }
    
    if "session_duration" in df.columns:
        agg_dict["session_duration"] = "mean"

    summary = df.groupby("group").agg(agg_dict).round(2)
    
    rename_cols = {
        "user_id": "total_users",
        "impressions": "total_impressions",
        "clicks": "total_clicks",
        "conversions": "total_conversions"
    }
    if "session_duration" in df.columns:
        rename_cols["session_duration"] = "avg_session_dur"
        
    summary = summary.rename(columns=rename_cols)

    summary["conversion_rate"] = conv_rate.round(4)
    summary["avg_ctr"]         = avg_ctr.round(4)

    # Lift columns (dynamic baseline)
    groups = summary.index.unique()
    if len(groups) > 0:
        base_group = "A" if "A" in groups else groups[0]
        base_cr  = summary.loc[base_group, "conversion_rate"]
        base_ctr = summary.loc[base_group, "avg_ctr"]
        summary["cr_lift_pct"]  = ((summary["conversion_rate"] - base_cr)  / base_cr * 100).round(2)
        summary["ctr_lift_pct"] = ((summary["avg_ctr"]         - base_ctr) / base_ctr * 100).round(2)
    else:
        summary["cr_lift_pct"] = 0.0
        summary["ctr_lift_pct"] = 0.0

    return summary.reset_index()


def print_metrics_report(df: pd.DataFrame) -> None:
    """Pretty-print the metrics report to stdout."""
    summary = compute_summary_table(df)
    print("\n" + "=" * 65)
    print("  A/B TEST — METRICS SUMMARY")
    print("=" * 65)
    print(summary.to_string(index=False))
    print("=" * 65)

    cr_a = summary.loc[summary["group"] == "A", "conversion_rate"].values[0]
    cr_b = summary.loc[summary["group"] == "B", "conversion_rate"].values[0]
    lift = (cr_b - cr_a) / cr_a * 100

    print(f"\n📊 Conversion Rate A : {cr_a:.2%}")
    print(f"📊 Conversion Rate B : {cr_b:.2%}")
    print(f"📈 Relative Lift     : {lift:+.1f}%")


if __name__ == "__main__":
    df = pd.read_csv("data/ab_test_clean.csv")
    print_metrics_report(df)
