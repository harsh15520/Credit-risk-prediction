## NTC Mortgage Credit Risk Prediction System (DPI + FREE-AI Aligned)

This project implements an end-to-end, **production-style credit risk prediction stack** for **New-to-Credit (NTC) mortgage applicants** in India, aligned with emerging **RBI FREE-AI** expectations around **fairness, transparency, explainability and governance**.

The system ingests **Digital Public Infrastructure (DPI)**-like signals (Account Aggregator, GSTn, utilities, rent, bureau-lite), applies a **deterministic bank rule engine**, and then performs **ML-based PD estimation** with **SHAP explainability**, exposed via a **FastAPI** endpoint.

### Module Overview

- `data_simulator.py`  
  - Generates a realistic **synthetic NTC dataset** (\>= 2,000 rows) with:
    - Account Aggregator-style signals (`aa_*`)
    - GSTn-like turnover and filing consistency (`gst_*`)
    - Utility and rent behaviour (`utility_*`, `rent_*`)
    - Bureau-lite / thin-file markers (`bureau_*`)
  - Explicitly shapes **class imbalance** for mortgage default (`default_flag` ~ 8%).

- `rule_engine.py`  
  - Implements a **hard gatekeeper** layer (`RuleEngine`) that evaluates:
    - Debt-to-Income (DTI), rent-to-income
    - Job stability, overdraws, overdue amounts
    - Basic footprint sufficiency for thin-file applicants  
  - Returns a `RuleResult` with:
    - `decision`: `RULE_REJECT` / `RULE_REFER` / `RULE_ACCEPT`
    - `passed`: whether ML should be invoked
    - `reasons`: human-readable rule rationales

- `feature_engineering.py`  
  - Computes **auditable, domain-specific ratios**:
    - `feat_dti`: Debt-to-Income ratio
    - `feat_income_stability_index`: tenure + GST + thin-file proxy
    - `feat_cashflow_volatility`: GST turnover volatility
    - `feat_rent_to_income`: Rent vs income
    - `feat_gst_turnover_consistency`: volatility + filing behaviour  
  - Adds supporting features (utility/rent discipline, bureau scaling, thin-file, AA overdraws).

- `ml_model.py`  
  - Trains an **XGBoost binary classifier** wrapped in an **imbalanced-learn SMOTE pipeline**:
    - **Stratified train/test split**
    - **SMOTE only on the training fold** (via pipeline) to avoid leakage
    - Lightweight **hyperparameter search** (depth, learning rate) with **StratifiedKFold CV**
  - Computes key **risk metrics**:
    - ROC-AUC, KS-statistic, PR-AUC
    - Train/test class balance  
  - Packages results into `ModelArtifacts` with a **model version tag** (`ntc_mortgage_xgb_v1`).

- `explainability.py`  
  - Builds a **SHAP TreeExplainer** on the trained XGBoost model.
  - Produces:
    - **Global feature importance** (`global_importance`) via mean |SHAP|
    - **Local explanations** per applicant:
      - Ranked feature contributions with values and SHAP impact
      - Base value and predicted PD
  - Output is structured for **customer-facing disclosure** and **internal audit**.

- `main.py`  
  - FastAPI app exposing `/predict-risk`:
    - Accepts **applicant JSON** (`ApplicantPayload`).
    - Runs **rule engine first**:
      - `RULE_REJECT` → direct reject with rules-only explanation (no ML).
      - `RULE_REFER` → flagged but still scored by ML (decision type `RULE+ML`).
      - `RULE_ACCEPT` → proceed to ML normally.
    - Applies **feature engineering** and calls the trained **XGBoost+SMOTE pipeline**.
    - Returns `PredictResponse` with:
      - **Decision**: `Approve` / `Review` / `Reject`
      - **Decision type**: `RULE`, `ML`, or `RULE+ML`
      - **PD score**
      - **Rule engine rationale**
      - **Model metadata** (version, metrics)
      - **SHAP explanation payload**
  - Adds **logging hooks** for audit:
    - Correlation ID per request
    - Rule outcome, ML decision, PD score, and model version.

### Installation

```bash
cd credit-risk
python -m venv .venv
source .venv/Scripts/activate  # Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### Training & Synthetic Data

The API initialises the model automatically at startup:

- **Training data**: generated via `generate_synthetic_dataset` (>= 2,000 rows)
- **Class imbalance**: controlled by `SyntheticConfig.default_rate_target` (default 8%)
- **Train/test split**: stratified, with **SMOTE applied only on the training set** inside the pipeline

To generate and inspect the synthetic dataset manually:

```bash
python data_simulator.py
```

This will create `synthetic_ntc_mortgage_dataset.csv`.

### Running the API

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

API docs will be available at `http://localhost:8000/docs`.

### Example Request

```bash
curl -X POST "http://localhost:8000/predict-risk" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 32,
    "employment_type": "self_employed",
    "city_tier": 2,
    "monthly_income": 90000,
    "months_in_job": 24,
    "aa_avg_monthly_balance": 120000,
    "aa_num_overdraws": 1,
    "aa_credit_utilisation": 0.35,
    "aa_monthly_emi_obligations": 25000,
    "gst_monthly_turnover_mean": 550000,
    "gst_monthly_turnover_std": 80000,
    "gst_filing_compliance_ratio": 0.92,
    "utility_on_time_ratio_12m": 0.95,
    "utility_disconnections_12m": 0,
    "rent_amount": 22000,
    "rent_on_time_ratio_12m": 0.9,
    "bureau_thin_file_flag": 1,
    "bureau_enquiries_6m": 1,
    "bureau_active_tradelines": 1,
    "bureau_overdue_amount": 5000
  }'
```

### Example Response (shape)

```json
{
  "correlation_id": "b1a52d2b-8d9a-4b74-9c40-6a7e6a4f4d9e",
  "decision": "Review",
  "decision_type": "ML",
  "pd_score": 0.1234,
  "rule_engine": {
    "passed": true,
    "decision": "RULE_ACCEPT",
    "reasons": []
  },
  "model_metadata": {
    "model_version": "ntc_mortgage_xgb_v1",
    "metrics": {
      "roc_auc": 0.82,
      "ks_statistic": 0.46,
      "pr_auc": 0.29,
      "cv_roc_auc": 0.81,
      "n_train": 1500,
      "n_test": 500,
      "class_balance_train": 0.08,
      "class_balance_test": 0.08
    }
  },
  "shap_explanation": {
    "model_version": "ntc_mortgage_xgb_v1",
    "predicted_pd": 0.1234,
    "base_value": 0.08,
    "top_contributions": [
      {
        "feature": "feat_dti",
        "feature_value": 0.28,
        "shap_value": 0.04,
        "rank": 1
      }
      // ... remaining top features ...
    ],
    "all_contributions": [
      {
        "feature": "feat_dti",
        "feature_value": 0.28,
        "shap_value": 0.04,
        "rank": 1
      }
      // ...
    ]
  }
}
```

### Governance, Compliance & FREE-AI Alignment

- **Separation of concerns**
  - `rule_engine.py` contains **only deterministic banking rules**.
  - `ml_model.py` and `explainability.py` handle **model training and SHAP**.
  - `main.py` orchestrates the flow but does **not** embed business rules inside the model.

- **Explainability & Disclosure**
  - Every ML-based decision is accompanied by a **ranked list of feature contributions**.
  - For pure rule rejections, the API returns a **rules-only explanation** (no model call) to avoid overreach.

- **Auditability & Data Lineage**
  - Each request is tagged with a **correlation ID** and logged alongside:
    - Rule decision and reasons
    - Final decision and PD score
    - Model version and metrics
  - Synthetic data generation and feature logic are **fully deterministic and code-defined**, allowing replayable audits.

- **Fairness Considerations**
  - Only **non-sensitive demographics** (age, employment type, city tier) are used.
  - Risk signals are principally derived from **behavioural and cashflow DPI metrics** rather than protected attributes.

This setup is intended as a **reference architecture** and can be extended with:

- Real AA/GSTn integrations
- Model monitoring (drift, stability, fairness tests)
- Policy versioning and rule governance registries

