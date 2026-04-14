"""
clean_data.py
=============
Production-grade data cleaning pipeline for the A/B test dataset.

Cleaning steps
--------------
1. Remove exact duplicate rows (same user_id & group).
2. Handle missing values (numeric cols → median imputation; flags cols).
3. Enforce group exclusivity — each user_id must belong to exactly one group.
4. Validate balanced split (within ±5 % of 50/50).
5. Business rule validation (clicks ≤ impressions, conversions ≤ clicks).
6. Export cleaned CSV for downstream analysis & Power BI.
"""

import pandas as pd
import numpy as np
from pathlib import Path


# ── Configuration ─────────────────────────────────────────────────────────────
RAW_PATH   = "data/ab_test_raw.csv"
CLEAN_PATH = "data/ab_test_clean.csv"
BALANCE_TOLERANCE = 0.05   # Acceptable deviation from 50/50 split


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    """Load the raw dataset and report shape at intake."""
    df = pd.read_csv(path)
    print(f"[LOAD] Ingested {len(df):,} rows × {df.shape[1]} columns from '{path}'")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove exact duplicate rows.
    A duplicate is defined as the same user_id appearing more than once —
    this simulates the server double-logging issue introduced during generation.
    We keep the first occurrence.
    """
    before = len(df)
    df = df.drop_duplicates(subset=["user_id"], keep="first")
    removed = before - len(df)
    print(f"[DEDUP]  Removed {removed:,} duplicate rows  →  {len(df):,} remain")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing numeric values.

    Strategy:
    - `impressions`, `clicks`, `conversions`: group-specific median (respects
      the structural difference between A and B).
    - `session_duration`: group-specific median.
    - Flag imputed rows with `is_imputed=True` for transparency.
    """
    numeric_cols = ["impressions", "clicks", "conversions", "session_duration"]

    # Identify rows that had ANY missing value before imputation
    df["is_imputed"] = df[numeric_cols].isnull().any(axis=1)

    for col in numeric_cols:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            # Group-level median to preserve inter-group structure
            df[col] = df.groupby("group")[col].transform(
                lambda x: x.fillna(x.median())
            )
            print(f"[IMPUTE] '{col}': {null_count:,} values filled with group median")

    return df


def enforce_group_exclusivity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate that each user_id belongs to exactly one group.
    In a correctly randomised experiment this should always pass;
    if it fails, it indicates a bucketing bug (users leaked between arms).
    Users appearing in both A and B are removed entirely.
    """
    group_counts = df.groupby("user_id")["group"].nunique()
    leakers = group_counts[group_counts > 1].index
    if len(leakers) > 0:
        df = df[~df["user_id"].isin(leakers)]
        print(f"[WARN]   Removed {len(leakers):,} users with cross-group contamination")
    else:
        print("[CHECK]  Group exclusivity ✓ (no users in both A and B)")
    return df


def validate_balance(df: pd.DataFrame) -> None:
    """
    Assert the A/B split is within the acceptable tolerance.
    Raises ValueError if the split is too unbalanced.
    """
    counts = df["group"].value_counts(normalize=True)
    for grp, ratio in counts.items():
        deviation = abs(ratio - 0.50)
        if deviation > BALANCE_TOLERANCE:
            raise ValueError(
                f"Group '{grp}' has {ratio:.1%} of users — "
                f"deviation {deviation:.1%} exceeds tolerance {BALANCE_TOLERANCE:.0%}."
            )
    print(f"[CHECK]  Split balance ✓  A={counts.get('A',0):.1%}  B={counts.get('B',0):.1%}")


def enforce_business_rules(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enforce logical constraints inherent to the domain:
    - clicks ≤ impressions  (can't click more than you see)
    - conversions ≤ clicks  (can't convert without clicking)
    Rows violating these are capped rather than dropped to preserve volume.
    """
    # Cap clicks at impressions
    violations_c = (df["clicks"] > df["impressions"]).sum()
    df["clicks"] = df[["clicks", "impressions"]].min(axis=1)

    # Cap conversions at clicks
    violations_cv = (df["conversions"] > df["clicks"]).sum()
    df["conversions"] = df[["conversions", "clicks"]].min(axis=1)

    print(f"[RULES]  Capped {violations_c:,} click-overflow rows, "
          f"{violations_cv:,} conversion-overflow rows")
    return df


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute derived columns that are used downstream in analysis and visuals.
    These are included in the Power BI-ready export.
    """
    df["ctr"]             = (df["clicks"] / df["impressions"]).round(4)
    df["converted"]       = (df["conversions"] > 0).astype(int)
    df["clicks_bucket"]   = pd.cut(
        df["clicks"],
        bins=[-1, 0, 5, 15, 30, np.inf],
        labels=["0", "1–5", "6–15", "16–30", "30+"]
    )
    df["session_bucket"]  = pd.cut(
        df["session_duration"],
        bins=[0, 60, 120, 180, 300, np.inf],
        labels=["<1min", "1–2min", "2–3min", "3–5min", "5min+"]
    )
    print("[DERIVE] Added columns: ctr, converted, clicks_bucket, session_bucket")
    return df


def clean_pipeline(raw_path: str = RAW_PATH,
                   clean_path: str = CLEAN_PATH) -> pd.DataFrame:
    """
    Run all cleaning steps in sequence and save the result.

    Returns
    -------
    pd.DataFrame : fully cleaned and enriched dataset.
    """
    print("=" * 60)
    print("  A/B TEST DATA CLEANING PIPELINE")
    print("=" * 60)

    df = load_raw(raw_path)

    # Step 1 — Deduplication
    df = remove_duplicates(df)

    # Step 2 — Missing value treatment
    df = handle_missing_values(df)

    # Step 3 — Group exclusivity
    df = enforce_group_exclusivity(df)

    # Step 4 — Balance check
    validate_balance(df)

    # Step 5 — Business rule validation
    df = enforce_business_rules(df)

    # Step 6 — Derived columns for downstream use
    df = add_derived_columns(df)

    # Export
    Path(clean_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(clean_path, index=False)
    print(f"\n[SUCCESS] Clean dataset saved → {clean_path}  ({len(df):,} rows)")
    print(f"          Final schema:\n{df.dtypes.to_string()}")
    print("=" * 60)
    return df


if __name__ == "__main__":
    clean_pipeline()
