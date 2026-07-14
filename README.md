# Healthcare Provider Fraud Detection Analytics

End-to-end analytics project on the Kaggle **"Healthcare Provider Fraud Detection Analysis"** dataset (CMS Medicare-derived claims data) — 5,410 providers, 138,556 beneficiaries, and over 558,000 inpatient/outpatient claims. The pipeline goes from raw multi-table claims data through cleaning and joining, exploratory analysis, SQL-based analysis, provider-level fraud classification, and a deployed interactive dashboard.

## Why this matters

Healthcare fraud costs the US tens of billions of dollars annually, and CMS relies on claims-pattern analysis to flag providers for audit. This project builds a provider-level fraud risk model from claims and beneficiary data — the same broad approach (aggregate claim-level detail up to an entity level, then classify) used in real fraud-detection systems.

## Dataset

- Source: [Kaggle — Healthcare Provider Fraud Detection Analysis](https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis) (`rohitrox`)
- **Labels**: 5,410 providers, `PotentialFraud` Yes/No (506 flagged fraudulent, 9.4%)
- **Beneficiary**: 138,556 patients — demographics, chronic conditions, Medicare Part A/B coverage, annual reimbursement/deductible amounts
- **Inpatient claims**: 40,474 — admission/discharge dates, diagnosis codes, procedure codes, attending/operating/other physicians, amount reimbursed
- **Outpatient claims**: 517,737 — same claim structure, no admission/discharge dates
- The dataset's `Test*` files have no fraud labels (Kaggle competition holdout) — this project uses only the labeled `Train*` files, with its own train/test split for modeling

## Project structure

```
notebooks/
  01_etl.ipynb                # clean, join claims to beneficiary + provider labels, engineer features
  02_eda.ipynb                 # claim/reimbursement distributions, fraud rate patterns
  03_deep_dive.ipynb           # provider-level claim patterns, physician overlap
  04_sql_analysis.ipynb        # SQLite + window functions
  05_predictive_modeling.ipynb # RandomForest provider fraud risk model
dashboard/
  app.py                       # Streamlit dashboard
data/
  raw/                         # train/test beneficiary, inpatient, outpatient, labels CSVs
  processed/                   # cleaned Parquet + SQLite outputs
```

## Tech stack

Python (pandas, NumPy) · SQLAlchemy + SQLite · scikit-learn · Streamlit + Plotly

## Setup

```
pip install -r requirements.txt
jupyter notebook
```
