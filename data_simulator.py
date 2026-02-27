import json
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


@dataclass
class SyntheticConfig:
    n_rows: int = 2000
    default_rate_target: float = 0.08  # 8% target default rate reflecting mortgage portfolios


def _simulate_demographics(n: int) -> pd.DataFrame:
    ages = np.random.randint(24, 60, size=n)
    employment_types = np.random.choice(
        ["salaried", "self_employed", "gig_worker"], size=n, p=[0.6, 0.3, 0.1]
    )
    city_tier = np.random.choice([1, 2, 3], size=n, p=[0.4, 0.35, 0.25])

    base_income = np.where(
        employment_types == "salaried",
        np.random.normal(80000, 20000, size=n),
        np.random.normal(100000, 40000, size=n),
    )
    base_income = np.clip(base_income, 25000, None)
    months_in_job = np.random.randint(3, 180, size=n)

    return pd.DataFrame(
        {
            "age": ages,
            "employment_type": employment_types,
            "city_tier": city_tier,
            "monthly_income": base_income.astype(int),
            "months_in_job": months_in_job,
        }
    )


def _simulate_aa_signals(df_demo: pd.DataFrame) -> pd.DataFrame:
    n = len(df_demo)
    income = df_demo["monthly_income"].values

    avg_balance = income * np.random.uniform(0.5, 2.0, size=n)
    num_overdraws = np.random.poisson(lam=0.5, size=n)
    credit_utilisation = np.random.beta(a=2, b=5, size=n)

    emi_obligations = income * np.random.uniform(0.05, 0.5, size=n) * credit_utilisation

    return pd.DataFrame(
        {
            "aa_avg_monthly_balance": avg_balance,
            "aa_num_overdraws": num_overdraws,
            "aa_credit_utilisation": credit_utilisation,
            "aa_monthly_emi_obligations": emi_obligations,
        }
    )


def _simulate_gst_signals(df_demo: pd.DataFrame) -> pd.DataFrame:
    n = len(df_demo)
    is_self_employed = (df_demo["employment_type"] == "self_employed").astype(int)
    base_turnover = df_demo["monthly_income"].values * np.random.uniform(3, 10, size=n)

    turnover_std = base_turnover * np.random.uniform(0.05, 0.6, size=n)
    filing_compliance_ratio = np.clip(
        np.random.beta(a=8, b=2, size=n) * (0.5 + 0.5 * is_self_employed), 0, 1
    )

    return pd.DataFrame(
        {
            "gst_monthly_turnover_mean": base_turnover,
            "gst_monthly_turnover_std": turnover_std,
            "gst_filing_compliance_ratio": filing_compliance_ratio,
        }
    )


def _simulate_utility_and_rent(df_demo: pd.DataFrame) -> pd.DataFrame:
    n = len(df_demo)
    income = df_demo["monthly_income"].values

    utility_on_time_ratio = np.random.beta(a=9, b=1.5, size=n)
    utility_disconnections = np.random.poisson(lam=(1 - utility_on_time_ratio) * 1.5)

    rent_share = np.random.uniform(0.15, 0.4, size=n)
    rent_amount = income * rent_share
    rent_on_time_ratio = np.clip(
        np.random.beta(a=9, b=2, size=n) * (income / income.max()), 0, 1
    )

    return pd.DataFrame(
        {
            "utility_on_time_ratio_12m": utility_on_time_ratio,
            "utility_disconnections_12m": utility_disconnections,
            "rent_amount": rent_amount,
            "rent_on_time_ratio_12m": rent_on_time_ratio,
        }
    )


def _simulate_bureau_lite(df_demo: pd.DataFrame) -> pd.DataFrame:
    n = len(df_demo)
    thin_file_flag = np.random.choice([0, 1], size=n, p=[0.4, 0.6])

    enquiries_6m = np.where(
        thin_file_flag == 1, np.random.poisson(lam=0.5, size=n), np.random.poisson(lam=2, size=n)
    )
    active_tradelines = np.where(
        thin_file_flag == 1, np.random.poisson(lam=1, size=n), np.random.poisson(lam=3, size=n)
    )
    overdue_amount = np.where(
        thin_file_flag == 1,
        np.random.exponential(scale=2000, size=n),
        np.random.exponential(scale=5000, size=n),
    )

    return pd.DataFrame(
        {
            "bureau_thin_file_flag": thin_file_flag,
            "bureau_enquiries_6m": enquiries_6m,
            "bureau_active_tradelines": active_tradelines,
            "bureau_overdue_amount": overdue_amount,
        }
    )


def _score_default_risk(df: pd.DataFrame) -> np.ndarray:
    """
    Generate a latent default probability combining multiple DPI signals.
    Higher is riskier.
    """
    dti = df["aa_monthly_emi_obligations"] / np.maximum(df["monthly_income"], 1)
    rent_to_income = df["rent_amount"] / np.maximum(df["monthly_income"], 1)
    income_instability = 1 - np.tanh(df["months_in_job"] / 60)

    cashflow_volatility = df["gst_monthly_turnover_std"] / np.maximum(
        df["gst_monthly_turnover_mean"], 1
    )

    utility_penalty = 1 - df["utility_on_time_ratio_12m"]
    rent_penalty = 1 - df["rent_on_time_ratio_12m"]

    bureau_risk = (
        0.2 * df["bureau_enquiries_6m"]
        + 0.3 * df["bureau_overdue_amount"] / 10000
        + 0.4 * df["bureau_thin_file_flag"]
    )

    raw_score = (
        2.5 * dti
        + 1.5 * rent_to_income
        + 1.2 * income_instability
        + 1.0 * cashflow_volatility
        + 1.0 * utility_penalty
        + 1.0 * rent_penalty
        + 1.3 * bureau_risk
    )

    standardized = (raw_score - raw_score.mean()) / (raw_score.std() + 1e-6)
    prob_default = 1 / (1 + np.exp(-standardized))
    prob_default = 0.5 * prob_default + 0.5 * np.clip(raw_score / (raw_score.max() + 1e-6), 0, 1)
    return np.clip(prob_default, 0, 1)


def _calibrate_labels(probabilities: np.ndarray, target_rate: float) -> np.ndarray:
    """
    Calibrate the threshold so that the achieved default rate matches target_rate approximately.
    """
    threshold = np.quantile(probabilities, 1 - target_rate)
    return (probabilities >= threshold).astype(int)


def generate_synthetic_dataset(config: SyntheticConfig = SyntheticConfig()) -> pd.DataFrame:
    """
    Generate a synthetic DPI-driven dataset for NTC mortgage risk.

    Columns are intentionally aligned with what the downstream model and
    feature engineering expect. The target label is `default_flag`.
    """
    n = config.n_rows

    demo = _simulate_demographics(n)
    aa = _simulate_aa_signals(demo)
    gst = _simulate_gst_signals(demo)
    util_rent = _simulate_utility_and_rent(demo)
    bureau = _simulate_bureau_lite(demo)

    df = pd.concat([demo, aa, gst, util_rent, bureau], axis=1)

    prob = _score_default_risk(df)
    labels = _calibrate_labels(prob, target_rate=config.default_rate_target)

    df["default_flag"] = labels
    df["latent_pd"] = prob

    return df


def to_aa_json_row(row: pd.Series) -> str:
    """
    Example representation of how the AA portion might look in JSON-style for a single applicant.
    This is primarily illustrative for the API contract.
    """
    aa_payload = {
        "avg_monthly_balance": float(row["aa_avg_monthly_balance"]),
        "num_overdraws": int(row["aa_num_overdraws"]),
        "credit_utilisation": float(row["aa_credit_utilisation"]),
        "monthly_emi_obligations": float(row["aa_monthly_emi_obligations"]),
    }
    return json.dumps(aa_payload)


if __name__ == "__main__":
    cfg = SyntheticConfig()
    df_out = generate_synthetic_dataset(cfg)
    df_out.to_csv("synthetic_ntc_mortgage_dataset.csv", index=False)
    print("Generated dataset with shape:", df_out.shape)

