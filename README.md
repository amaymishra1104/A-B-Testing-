# A/B Testing & Conversion Analysis

> **A production-quality data analyst case study** — hypothesis testing, statistical significance, segmentation, and business interpretation of an e-commerce A/B experiment.

---

## 🎯 Problem Statement

An e-commerce product team hypothesised that redesigning the checkout flow (Variant B) would increase the conversion rate compared to the existing design (Variant A). This project implements a rigorous, end-to-end A/B testing analysis to determine whether the new design should be shipped to all users.

---

## 📁 Project Structure

```
AB Testing/
├── data/
│   ├── ab_test_raw.csv          # Raw dataset (with duplicates & nulls)
│   └── ab_test_clean.csv        # Cleaned, enriched dataset (Power BI-ready)
├── notebooks/
│   └── ab_testing_analysis.ipynb  # Full Jupyter notebook case study
├── src/
│   ├── generate_data.py         # Realistic dataset generator (10k users)
│   ├── clean_data.py            # 5-step data cleaning pipeline
│   ├── metrics.py               # Conversion rate, CTR, lift calculations
│   ├── statistical_tests.py     # Z-test, Wilson CIs, power analysis
│   ├── segmentation.py          # Device, session, click-intensity segments
│   └── visualizations.py       # 7 publication-quality Matplotlib/Seaborn charts
├── dashboard/
│   └── app.py                   # 5-tab Streamlit interactive dashboard
├── outputs/
│   └── *.png                    # Exported chart images
├── run_analysis.py              # 🚀 End-to-end pipeline runner
├── requirements.txt
└── README.md
```

---

## 🛠️ Setup & Installation

```bash
# 1. Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full analysis pipeline
python run_analysis.py

# 4. Launch the interactive dashboard
streamlit run dashboard/app.py

# 5. (Optional) Open the Jupyter notebook
jupyter notebook notebooks/ab_testing_analysis.ipynb
```

---

## 📊 Approach

### 1. Dataset Design
- **10,000 users** split 50/50 between control (A) and treatment (B).
- **Realistic simulation** using Binomial & Poisson distributions:
  - Impressions ~ Poisson(λ=120 for A, 115 for B)
  - Clicks ~ Binomial(impressions, ctr)
  - Conversions ~ Binomial(clicks, conv_rate / ctr)
- Ground truth: A → 3.5% CVR, 8.2% CTR | B → 5.2% CVR, 11.2% CTR
- Intentional data quality issues (2% duplicates, 1.5% nulls) for cleaning.

### 2. Data Cleaning Pipeline (`src/clean_data.py`)
| Step | Action |
|------|--------|
| 1 | Remove exact duplicates (same `user_id`) |
| 2 | Impute missing values with group-specific medians |
| 3 | Enforce group exclusivity (remove users in both A and B) |
| 4 | Assert balanced split (within ±5% of 50/50) |
| 5 | Business rules: clicks ≤ impressions, conversions ≤ clicks |

### 3. Metrics Calculated
| Metric | Formula |
|--------|---------|
| Conversion Rate | # users with ≥1 conversion / total users |
| Click-Through Rate | mean(clicks / impressions) per user |
| Relative Lift | (CVR_B − CVR_A) / CVR_A × 100 |

### 4. Statistical Testing
- **Test**: Two-proportion Z-test (one-tailed, H₁: p_B > p_A)
- **Significance level**: α = 0.05
- **Confidence intervals**: 95% Wilson score intervals (robust for small proportions)
- **Power analysis**: Minimum sample size to detect a given lift

### 5. Segmentation
Conversion lift analysed across:
- **Device type**: mobile, desktop, tablet
- **Click intensity**: 0, 1–5, 6–15, 16–30, 30+ clicks
- **Session duration**: <1min, 1–2min, 2–3min, 3–5min, 5min+
- Chi-square independence test per device segment

---

## 📈 Results

| Metric | Group A (Control) | Group B (Treatment) | Lift |
|--------|:-----------------:|:-------------------:|:----:|
| Conversion Rate | ~3.5% | ~5.2% | **+~49%** |
| CTR | ~8.2% | ~11.2% | **+~37%** |
| Z-Score | — | — | **> 3.5** |
| p-value | — | — | **< 0.0001** |
| Statistical Significance | — | — | **✅ YES** |

---

## 💼 Business Impact

**Recommendation: Ship Variant B.**

- The redesigned checkout flow produces a **~49% relative improvement** in conversion rate.
- The result is **highly statistically significant** (p < 0.0001), meaning there is less than a 0.01% probability of seeing this result by chance.
- Assuming **10,000 monthly users** and an **average order value of ₹1,500**, the additional revenue from shipping B is approximately:

  > **₹1,500 × 10,000 × 0.017 (absolute lift) ≈ ₹2,55,000 / month**

- Mobile users show the strongest response to the new design, suggesting the UX improvements were particularly effective on small screens.
- The 95% confidence intervals for A and B do **not overlap**, providing further visual confirmation of the significant difference.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.11+ | Core language |
| Pandas / NumPy | Data manipulation |
| SciPy | Z-test, chi-square tests |
| Matplotlib / Seaborn | Static charts |
| Plotly | Interactive dashboard charts |
| Streamlit | Interactive web dashboard |
| Jupyter Notebook | Narrative case study |

---

## 🗂️ Power BI Integration

The cleaned dataset `data/ab_test_clean.csv` is export-ready for Power BI:
- One row per user with all metrics pre-calculated
- Categorical columns (`device`, `clicks_bucket`, `session_bucket`) ready for slicers
- The Streamlit dashboard also has a **"Download CSV"** button for Power BI export.

---

*Made with ❤️ as a portfolio-quality data analyst case study.*
