from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import (
    auc,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from data_simulator import SyntheticConfig, generate_synthetic_dataset
from feature_engineering import FeatureConfig, engineer_features


MODEL_VERSION = "ntc_mortgage_xgb_v1"


@dataclass
class ModelArtifacts:
    model: Any
    feature_names: List[str]
    metrics: Dict[str, float]
    model_version: str


def _compute_ks_statistic(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    return float(np.max(np.abs(tpr - fpr)))


def _build_pipeline() -> ImbPipeline:
    """
    XGBoost + SMOTE pipeline with reasonable defaults for NTC mortgage risk.
    """
    smote = SMOTE(random_state=42)
    xgb = XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        reg_alpha=0.0,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=4,
    )
    pipe = ImbPipeline([("smote", smote), ("xgb", xgb)])
    return pipe


def train_model_with_synthetic_data(
    n_rows: int = 2000,
) -> ModelArtifacts:
    """
    End-to-end training on synthetic DPI-driven data.
    Includes:
    - Stratified train/test split
    - SMOTE oversampling inside pipeline
    - Basic hyperparameter search via CV for learning_rate and max_depth (lightweight)
    """
    raw = generate_synthetic_dataset(SyntheticConfig(n_rows=n_rows))
    y = raw["default_flag"].values

    X_features, feature_names = engineer_features(raw, FeatureConfig())

    X_train, X_test, y_train, y_test = train_test_split(
        X_features.values,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42,
    )

    base_params = {
        "n_estimators": 150,
        "subsample": 0.9,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": 4,
    }

    candidates = [
        {"max_depth": 3, "learning_rate": 0.1},
        {"max_depth": 4, "learning_rate": 0.08},
        {"max_depth": 5, "learning_rate": 0.06},
    ]

    best_auc = -np.inf
    best_params = None
    best_model = None

    for cand in candidates:
        clf = XGBClassifier(**base_params, **cand)
        pipe = ImbPipeline([("smote", SMOTE(random_state=42)), ("xgb", clf)])

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        cv_scores: List[float] = []

        for train_idx, val_idx in cv.split(X_train, y_train):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]
            pipe.fit(X_tr, y_tr)
            y_val_pred = pipe.predict_proba(X_val)[:, 1]
            cv_scores.append(roc_auc_score(y_val, y_val_pred))

        mean_auc = float(np.mean(cv_scores))
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_params = cand
            best_model = pipe

    assert best_model is not None and best_params is not None

    best_model.fit(X_train, y_train)

    y_proba_test = best_model.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, y_proba_test)
    ks = _compute_ks_statistic(y_test, y_proba_test)

    precision, recall, _ = precision_recall_curve(y_test, y_proba_test)
    pr_auc = auc(recall, precision)

    metrics = {
        "roc_auc": float(roc_auc),
        "ks_statistic": float(ks),
        "pr_auc": float(pr_auc),
        "cv_roc_auc": float(best_auc),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "class_balance_train": float(np.mean(y_train)),
        "class_balance_test": float(np.mean(y_test)),
    }

    return ModelArtifacts(
        model=best_model,
        feature_names=feature_names,
        metrics=metrics,
        model_version=MODEL_VERSION,
    )


__all__ = [
    "ModelArtifacts",
    "MODEL_VERSION",
    "train_model_with_synthetic_data",
]

