from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shap

from ml_model import ModelArtifacts


@dataclass
class ShapArtifacts:
    explainer: Any
    global_importance: List[Dict[str, float]]


def build_shap_explainer(artifacts: ModelArtifacts, background: np.ndarray) -> ShapArtifacts:
    """
    Build a SHAP TreeExplainer on the trained XGBoost model.
    """
    booster = artifacts.model.named_steps["xgb"]
    explainer = shap.TreeExplainer(booster)

    background_sample = background
    if background_sample.shape[0] > 500:
        idx = np.random.choice(background_sample.shape[0], size=500, replace=False)
        background_sample = background_sample[idx]

    shap_values = explainer.shap_values(background_sample)
    if isinstance(shap_values, list):
        shap_arr = shap_values[1]
    else:
        shap_arr = shap_values

    mean_abs = np.mean(np.abs(shap_arr), axis=0)

    global_importance = [
        {"feature": f, "importance": float(imp)}
        for f, imp in sorted(
            zip(artifacts.feature_names, mean_abs), key=lambda x: x[1], reverse=True
        )
    ]

    return ShapArtifacts(explainer=explainer, global_importance=global_importance)


def explain_applicant(
    artifacts: ModelArtifacts,
    shap_artifacts: ShapArtifacts,
    features_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Produce a structured SHAP explanation payload for a single applicant.
    """
    assert len(features_df) == 1, "Expected single-row DataFrame for explanation"

    X = features_df.values
    shap_values = shap_artifacts.explainer.shap_values(X)
    if isinstance(shap_values, list):
        shap_row = shap_values[1][0]
    else:
        shap_row = shap_values[0]

    base_value = (
        shap_artifacts.explainer.expected_value[1]
        if isinstance(shap_artifacts.explainer.expected_value, (list, np.ndarray))
        else shap_artifacts.explainer.expected_value
    )

    proba = float(artifacts.model.predict_proba(X)[:, 1][0])

    contributions = []
    for i, fname in enumerate(artifacts.feature_names):
        contributions.append(
            {
                "feature": fname,
                "feature_value": float(features_df.iloc[0, i]),
                "shap_value": float(shap_row[i]),
            }
        )

    contributions_sorted = sorted(
        contributions, key=lambda c: abs(c["shap_value"]), reverse=True
    )
    for idx, c in enumerate(contributions_sorted):
        c["rank"] = idx + 1

    return {
        "model_version": artifacts.model_version,
        "predicted_pd": proba,
        "base_value": float(base_value),
        "top_contributions": contributions_sorted[:10],
        "all_contributions": contributions_sorted,
    }


__all__ = ["ShapArtifacts", "build_shap_explainer", "explain_applicant"]

