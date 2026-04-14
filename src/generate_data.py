"""
generate_data.py
================
Generates a realistic A/B test dataset simulating an e-commerce / SaaS
feature experiment with 10,000 users.

Design philosophy
-----------------
- Group A (control)  : existing design – lower CTR & conversion rate.
- Group B (treatment): redesigned CTA button + simplified checkout flow.
- Noise is injected realistically via Binomial / Poisson distributions.
- Intentional data quality issues (duplicates, nulls) are added so the
  cleaning pipeline has something meaningful to demonstrate.
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ── Reproducibility ──────────────────────────────────────────────────────────
RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)

# ── Experiment parameters ─────────────────────────────────────────────────────
N_USERS          = 10_000          # Total users in the experiment
SPLIT_RATIO      = 0.50            # 50 % control, 50 % treatment

# Group A (control) — baseline performance
A_IMPRESSION_MEAN = 120            # Average page impressions per user
A_CTR             = 0.082          # 8.2 % click-through rate
A_CONV_RATE       = 0.035          # 3.5 % conversion rate

# Group B (treatment) — improved variant
B_IMPRESSION_MEAN = 115            # Slightly fewer impressions (faster UX)
B_CTR             = 0.112          # 11.2 % CTR (better CTA visibility)
B_CONV_RATE       = 0.052          # 5.2 % conversion rate (cleaner checkout)

# Data quality parameters
DUPLICATE_FRAC    = 0.02           # 2 % of rows duplicated
NULL_FRAC         = 0.015          # 1.5 % of cells randomly nulled


def _generate_group(group_label: str,
                    n: int,
                    impression_mean: float,
                    ctr: float,
                    conv_rate: float,
                    start_id: int) -> pd.DataFrame:
    """
    Generate one arm of the A/B experiment.

    Impressions follow a Poisson distribution (count data).
    Clicks are Binomially distributed conditioned on impressions.
    Conversions are Binomially distributed conditioned on clicks
    (a user can only convert if they clicked first).
    """
    user_ids    = np.arange(start_id, start_id + n)
    impressions = rng.poisson(lam=impression_mean, size=n).clip(min=1)

    # Clicks ← Binomial(impressions, ctr)
    clicks      = rng.binomial(n=impressions, p=ctr)

    # Conversion: each user either converts or doesn't (user-level Bernoulli).
    # This correctly simulates a 3.5%/5.2% overall conversion rate.
    # A user can only convert if they clicked at least once (realistic funnel).
    clicked = (clicks > 0).astype(int)
    conv_given_click = min(conv_rate / max(ctr, 1e-9), 1.0)  # P(convert | clicked)
    conversions = clicked * rng.binomial(n=1, p=conv_given_click, size=n)

    # --- Derived session quality score (adds realism for segmentation) ---
    session_duration_s = rng.normal(
        loc=180 + (50 if group_label == "B" else 0),   # B users stay longer
        scale=60, size=n
    ).clip(min=10).round(1)

    device_choices = rng.choice(
        ["mobile", "desktop", "tablet"],
        size=n,
        p=[0.55, 0.37, 0.08]
    )

    return pd.DataFrame({
        "user_id":          user_ids,
        "group":            group_label,
        "device":           device_choices,
        "impressions":      impressions,
        "clicks":           clicks,
        "conversions":      conversions,
        "session_duration": session_duration_s,
    })


def _inject_data_quality_issues(df: pd.DataFrame) -> pd.DataFrame:
    """
    Deliberately introduce duplicates and missing values to make the
    data-cleaning step non-trivial.
    """
    n = len(df)

    # 1. Duplicate rows (same user appearing twice — e.g., server log bug)
    n_dupes = int(n * DUPLICATE_FRAC)
    dupe_idx = rng.choice(df.index, size=n_dupes, replace=False)
    dupes    = df.loc[dupe_idx].copy()
    df       = pd.concat([df, dupes], ignore_index=True)

    # 2. Randomly null out some values across numeric columns
    numeric_cols = ["impressions", "clicks", "conversions", "session_duration"]
    for col in numeric_cols:
        null_idx = rng.choice(df.index, size=int(len(df) * NULL_FRAC), replace=False)
        df.loc[null_idx, col] = np.nan

    # 3. Shuffle so duplicates are not all at the end
    df = df.sample(frac=1, random_state=RNG_SEED).reset_index(drop=True)
    return df


def generate_dataset(output_path: str = "data/ab_test_raw.csv") -> pd.DataFrame:
    """
    Main entry point: generate, corrupt, and save the raw dataset.

    Returns
    -------
    pd.DataFrame : the raw (uncleaned) dataset.
    """
    n_A = int(N_USERS * SPLIT_RATIO)
    n_B = N_USERS - n_A

    print(f"[INFO] Generating Group A: {n_A:,} users …")
    group_a = _generate_group("A", n_A, A_IMPRESSION_MEAN, A_CTR, A_CONV_RATE, start_id=1)

    print(f"[INFO] Generating Group B: {n_B:,} users …")
    group_b = _generate_group("B", n_B, B_IMPRESSION_MEAN, B_CTR, B_CONV_RATE, start_id=n_A + 1)

    df = pd.concat([group_a, group_b], ignore_index=True)

    print("[INFO] Injecting realistic data quality issues …")
    df = _inject_data_quality_issues(df)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"[SUCCESS] Raw dataset saved → {output_path}  ({len(df):,} rows)")
    print(f"          Columns: {list(df.columns)}")
    print(f"          Missing values:\n{df.isnull().sum()}")
    return df


if __name__ == "__main__":
    generate_dataset()
