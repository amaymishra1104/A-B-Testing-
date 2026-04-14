"""
statistical_tests.py
====================
Hypothesis testing for the A/B experiment.

Tests performed
---------------
1. Two-proportion Z-test for conversion rates.
   H₀ : p_B ≤ p_A  (treatment is no better)
   H₁ : p_B > p_A  (treatment improves conversion — one-tailed)

2. 95% Wilson confidence intervals for each group's conversion rate.

Wilson intervals are preferred over the naïve Wald interval because they
remain valid when proportions are near 0 or 1, which is common in conversion
rate data.
"""

import numpy as np
import pandas as pd
from scipy import stats


# ── Z-test ────────────────────────────────────────────────────────────────────

def two_proportion_z_test(
    n_a: int, conv_a: int,
    n_b: int, conv_b: int,
    alpha: float = 0.05
) -> dict:
    """
    Perform a one-tailed two-proportion Z-test.

    Parameters
    ----------
    n_a, conv_a : sample size and number of converters in group A.
    n_b, conv_b : sample size and number of converters in group B.
    alpha       : significance level (default 0.05).

    Returns
    -------
    dict with keys: p_a, p_b, z_score, p_value, significant, interpretation.
    """
    p_a = conv_a / n_a
    p_b = conv_b / n_b

    # Pooled proportion under H₀
    p_pool = (conv_a + conv_b) / (n_a + n_b)

    # Standard error of the difference
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))

    # Z-score (positive means B > A)
    z = (p_b - p_a) / se

    # One-tailed p-value: P(Z > z | H₀)
    p_value = 1 - stats.norm.cdf(z)

    significant = p_value < alpha

    interpretation = (
        f"The test IS statistically significant (p={p_value:.4f} < α={alpha}).\n"
        f"We REJECT the null hypothesis. Variant B's conversion rate ({p_b:.2%}) "
        f"is significantly higher than Variant A's ({p_a:.2%}).\n"
        f"Business insight: Deploying Variant B is backed by statistical evidence "
        f"and should improve conversions by ~{(p_b - p_a):.2%} in absolute terms "
        f"(+{(p_b - p_a) / p_a * 100:.1f}% relative lift)."
        if significant else
        f"The test is NOT statistically significant (p={p_value:.4f} ≥ α={alpha}).\n"
        f"We FAIL TO REJECT the null hypothesis. There is insufficient evidence "
        f"that Variant B outperforms Variant A.\n"
        f"Business insight: Do not roll out Variant B yet. Consider running the "
        f"experiment longer to accumulate more statistical power."
    )

    return {
        "p_a":            round(p_a, 6),
        "p_b":            round(p_b, 6),
        "pooled_p":       round(p_pool, 6),
        "z_score":        round(z, 4),
        "p_value":        round(p_value, 6),
        "significant":    significant,
        "alpha":          alpha,
        "interpretation": interpretation,
    }


# ── Wilson Confidence Intervals ───────────────────────────────────────────────

def wilson_ci(n: int, k: int, confidence: float = 0.95) -> tuple[float, float]:
    """
    Compute the Wilson score confidence interval for a proportion.

    Parameters
    ----------
    n          : sample size.
    k          : number of successes (converters).
    confidence : confidence level (default 0.95).

    Returns
    -------
    (lower, upper) tuple of floats.
    """
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p_hat = k / n
    denom = 1 + z**2 / n
    centre = (p_hat + z**2 / (2 * n)) / denom
    margin = z * np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def compute_confidence_intervals(df: pd.DataFrame,
                                 confidence: float = 0.95) -> pd.DataFrame:
    """
    Return a DataFrame with Wilson CIs for each group.

    Columns: group, conversion_rate, ci_lower, ci_upper, ci_width.
    """
    rows = []
    for grp, gdf in df.groupby("group"):
        n    = len(gdf)
        k    = gdf["converted"].sum()
        p    = k / n
        lo, hi = wilson_ci(n, k, confidence)
        rows.append({
            "group":           grp,
            "n":               n,
            "converters":      k,
            "conversion_rate": round(p, 6),
            "ci_lower":        round(lo, 6),
            "ci_upper":        round(hi, 6),
            "ci_width":        round(hi - lo, 6),
        })
    return pd.DataFrame(rows)


# ── Power analysis (bonus) ────────────────────────────────────────────────────

def minimum_sample_size(p_a: float, lift: float,
                        alpha: float = 0.05,
                        power: float = 0.80) -> int:
    """
    Estimate minimum sample size per group to detect a given lift.

    Uses the standard two-proportion formula (one-tailed).

    Parameters
    ----------
    p_a   : baseline conversion rate (group A).
    lift  : relative uplift to detect (e.g., 0.50 = detects 50 % improvement).
    alpha : significance level.
    power : desired statistical power.
    """
    p_b    = p_a * (1 + lift)
    p_bar  = (p_a + p_b) / 2
    z_a    = stats.norm.ppf(1 - alpha)
    z_b    = stats.norm.ppf(power)
    se_h0  = np.sqrt(2 * p_bar * (1 - p_bar))
    se_h1  = np.sqrt(p_a * (1 - p_a) + p_b * (1 - p_b))
    n      = ((z_a * se_h0 + z_b * se_h1) / (p_b - p_a)) ** 2
    return int(np.ceil(n))


# ── Reporting ─────────────────────────────────────────────────────────────────

def run_full_test(df: pd.DataFrame) -> dict:
    """
    Orchestrate all tests and return a unified results dictionary.
    """
    groups = df["group"].unique()
    if len(groups) < 2:
        raise ValueError("Need at least 2 groups for A/B testing.")
        
    grp_a_name, grp_b_name = groups[0], groups[1]
    
    grp_a = df[df["group"] == grp_a_name]
    grp_b = df[df["group"] == grp_b_name]

    n_a, conv_a = len(grp_a), grp_a["converted"].sum()
    n_b, conv_b = len(grp_b), grp_b["converted"].sum()
    
    if n_a < 5 or n_b < 5:
        raise ValueError("Insufficient data for reliable statistical testing (n < 5 per group).")
        
    if (conv_a == 0 and conv_b == 0) or (conv_a == n_a and conv_b == n_b):
        raise ValueError("Insufficient data for reliable statistical testing (conversions all 0 or all 1).")

    z_results = two_proportion_z_test(n_a, conv_a, n_b, conv_b)
    ci_df     = compute_confidence_intervals(df)

    mss = minimum_sample_size(p_a=max(z_results["p_a"], 0.0001), lift=0.30)

    return {
        "z_test": z_results,
        "confidence_intervals": ci_df,
        "min_sample_size_30pct_lift": mss,
        "group_names": (grp_a_name, grp_b_name)
    }


def print_test_report(df: pd.DataFrame) -> None:
    """Pretty-print the full statistical test report."""
    results = run_full_test(df)
    zt      = results["z_test"]
    ci_df   = results["confidence_intervals"]

    print("\n" + "=" * 65)
    print("  STATISTICAL HYPOTHESIS TEST RESULTS")
    print("=" * 65)
    print(f"  H₀ : p_B ≤ p_A  (no improvement)")
    print(f"  H₁ : p_B > p_A  (B has higher conversion rate)")
    print("-" * 65)
    print(f"  Conversion Rate A : {zt['p_a']:.4%}")
    print(f"  Conversion Rate B : {zt['p_b']:.4%}")
    print(f"  Pooled Proportion : {zt['pooled_p']:.4%}")
    print(f"  Z-Score           : {zt['z_score']:.4f}")
    print(f"  p-value (1-tail)  : {zt['p_value']:.6f}")
    print(f"  α (threshold)     : {zt['alpha']}")
    print(f"  Significant?      : {'✅ YES' if zt['significant'] else '❌ NO'}")
    print("-" * 65)
    print("  95% CONFIDENCE INTERVALS")
    print(ci_df.to_string(index=False))
    print("-" * 65)
    print("  INTERPRETATION:")
    for line in zt["interpretation"].split("\n"):
        print(f"  {line}")
    print("-" * 65)
    print(f"  Min. sample/group to detect +30% lift: {results['min_sample_size_30pct_lift']:,}")
    print("=" * 65)


if __name__ == "__main__":
    df = pd.read_csv("data/ab_test_clean.csv")
    print_test_report(df)
