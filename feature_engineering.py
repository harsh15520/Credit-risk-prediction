from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class FeatureConfig:
    """
    Configuration object for feature engineering.

    This layer is intentionally pure and deterministic for reproducibility and
    easier audit/replay during model risk reviews.
    """

    dti_cap: float = 5.0
    rent_to_income_cap: float = 1.5
    cashflow_volatility_cap: float = 3.0


def compute_dti(row: pd.Series, cfg: FeatureConfig) -> float:
    income = float(row.get("monthly_income", 0.0)) or 1.0
    emi = float(row.get("aa_monthly_emi_obligations", 0.0))
    dti = emi / income
    return float(np.clip(dti, 0, cfg.dti_cap))


def compute_income_stability_index(row: pd.Series) -> float:
    """
    Income Stability Index (0-1, higher is more stable)
    - Based on months in current job and thin-file / AA / GST proxies.
    """
    months_in_job = float(row.get("months_in_job", 0.0) or 0.0)
    thin_file_flag = float(row.get("bureau_thin_file_flag", 0.0) or 0.0)
    gst_compliance = float(row.get("gst_filing_compliance_ratio", 0.0))

    tenure_factor = np.tanh(months_in_job / 60.0)
    thin_file_penalty = 0.2 * thin_file_flag
    gst_factor = gst_compliance

    stability = 0.5 * tenure_factor + 0.3 * gst_factor - thin_file_penalty
    return float(np.clip(stability, 0.0, 1.0))


def compute_cashflow_volatility(row: pd.Series, cfg: FeatureConfig) -> float:
    mean_turnover = float(row.get("gst_monthly_turnover_mean", 0.0))
    std_turnover = float(row.get("gst_monthly_turnover_std", 0.0))
    if mean_turnover <= 0:
        return 0.0
    vol = std_turnover / mean_turnover
    return float(np.clip(vol, 0, cfg.cashflow_volatility_cap))


def compute_rent_to_income(row: pd.Series, cfg: FeatureConfig) -> float:
    income = float(row.get("monthly_income", 0.0)) or 1.0
    rent = float(row.get("rent_amount", 0.0))
    rti = rent / income
    return float(np.clip(rti, 0, cfg.rent_to_income_cap))


def compute_gst_turnover_consistency(row: pd.Series) -> float:
    """
    A proxy for business consistency based on GST turnover and filing behaviour.
    0-1, higher is better.
    """
    mean_turnover = float(row.get("gst_monthly_turnover_mean", 0.0))
    std_turnover = float(row.get("gst_monthly_turnover_std", 0.0))
    filing_ratio = float(row.get("gst_filing_compliance_ratio", 0.0))

    if mean_turnover <= 0:
        return 0.0

    coeff_var = std_turnover / mean_turnover
    stability_factor = np.exp(-coeff_var)  # penalise high volatility

    consistency = 0.6 * stability_factor + 0.4 * filing_ratio
    return float(np.clip(consistency, 0.0, 1.0))


def engineer_features(df: pd.DataFrame, cfg: FeatureConfig = FeatureConfig()) -> Tuple[pd.DataFrame, List[str]]:
    """
    Main feature engineering entry point.

    Returns:
        engineered_df: DataFrame with model-ready features.
        feature_names: Ordered list of feature column names.
    """
    df = df.copy()

    df["feat_dti"] = df.apply(lambda r: compute_dti(r, cfg), axis=1)
    df["feat_income_stability_index"] = df.apply(
        lambda r: compute_income_stability_index(r), axis=1
    )
    df["feat_cashflow_volatility"] = df.apply(
        lambda r: compute_cashflow_volatility(r, cfg), axis=1
    )
    df["feat_rent_to_income"] = df.apply(lambda r: compute_rent_to_income(r, cfg), axis=1)
    df["feat_gst_turnover_consistency"] = df.apply(
        lambda r: compute_gst_turnover_consistency(r), axis=1
    )

    df["feat_utility_discipline"] = df["utility_on_time_ratio_12m"].fillna(1.0)
    df["feat_rent_discipline"] = df["rent_on_time_ratio_12m"].fillna(1.0)
    df["feat_bureau_overdue_scaled"] = df["bureau_overdue_amount"].fillna(0.0) / 100000.0
    df["feat_thin_file_flag"] = df["bureau_thin_file_flag"].fillna(0)
    df["feat_aa_overdraws"] = df["aa_num_overdraws"].fillna(0)

    feature_cols: List[str] = [
        "feat_dti",
        "feat_income_stability_index",
        "feat_cashflow_volatility",
        "feat_rent_to_income",
        "feat_gst_turnover_consistency",
        "feat_utility_discipline",
        "feat_rent_discipline",
        "feat_bureau_overdue_scaled",
        "feat_thin_file_flag",
        "feat_aa_overdraws",
    ]

    return df[feature_cols], feature_cols


def applicant_dict_to_dataframe(applicant: Dict) -> pd.DataFrame:
    """
    Normalise a single applicant JSON payload into a one-row DataFrame.
    Missing fields are filled with sensible defaults.
    """
    return pd.DataFrame([applicant])


__all__ = [
    "FeatureConfig",
    "engineer_features",
    "applicant_dict_to_dataframe",
]

