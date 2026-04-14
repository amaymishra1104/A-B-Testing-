"""
run_analysis.py
===============
End-to-end runner script.
Executes the full pipeline: generate → clean → analyse → chart.
Run from the project root:  python run_analysis.py
"""

import sys, os

# Ensure the project root is on the Python path so `src.*` imports work
sys.path.insert(0, os.path.dirname(__file__))

from src.generate_data      import generate_dataset
from src.clean_data         import clean_pipeline
from src.metrics            import print_metrics_report
from src.statistical_tests  import print_test_report, compute_confidence_intervals
from src.segmentation       import print_segmentation_report
from src.visualizations     import generate_all_charts

import pandas as pd


def main():
    print("\n" + "🔬 " * 20)
    print("  A/B TESTING & CONVERSION ANALYSIS — FULL RUN")
    print("🔬 " * 20)

    # ── 1. Data generation ──────────────────────────────────────────────────
    print("\n[STEP 1/5] Generating dataset …")
    generate_dataset("data/ab_test_raw.csv")

    # ── 2. Data cleaning ───────────────────────────────────────────────────
    print("\n[STEP 2/5] Running cleaning pipeline …")
    df = clean_pipeline("data/ab_test_raw.csv", "data/ab_test_clean.csv")

    # ── 3. Metrics ─────────────────────────────────────────────────────────
    print("\n[STEP 3/5] Computing metrics …")
    print_metrics_report(df)

    # ── 4. Statistical tests ──────────────────────────────────────────────
    print("\n[STEP 4/5] Running statistical tests …")
    print_test_report(df)

    # ── 5. Segmentation ───────────────────────────────────────────────────
    print("\n[STEP 5/5] Segmentation analysis …")
    print_segmentation_report(df)

    # ── Charts ────────────────────────────────────────────────────────────
    print("\n[CHARTS] Generating all visualizations …")
    ci_df = compute_confidence_intervals(df)
    generate_all_charts(df, ci_df)

    print("\n✅  Pipeline complete. Open 'outputs/' to view charts.")
    print("    Launch dashboard: streamlit run dashboard/app.py")
    print("    Open notebook:    jupyter notebook notebooks/ab_testing_analysis.ipynb\n")


if __name__ == "__main__":
    main()
