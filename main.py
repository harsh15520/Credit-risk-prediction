import logging
import uuid
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from data_simulator import SyntheticConfig, generate_synthetic_dataset
from explainability import ShapArtifacts, build_shap_explainer, explain_applicant
from feature_engineering import FeatureConfig, applicant_dict_to_dataframe, engineer_features
from ml_model import ModelArtifacts, train_model_with_synthetic_data
from rule_engine import RuleEngine


logger = logging.getLogger("ntc_mortgage_risk")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)


class ApplicantPayload(BaseModel):
    # Demographics (non-sensitive)
    age: Optional[int] = Field(None, description="Age in years")
    employment_type: Optional[str] = Field(
        None, description="Employment type: salaried, self_employed, gig_worker"
    )
    city_tier: Optional[int] = Field(None, description="City tier as 1/2/3")
    monthly_income: float = Field(..., description="Declared average monthly income (INR)")
    months_in_job: Optional[int] = Field(
        None, description="Months in current job or business"
    )

    # Account Aggregator-like DPI
    aa_avg_monthly_balance: Optional[float] = None
    aa_num_overdraws: Optional[int] = None
    aa_credit_utilisation: Optional[float] = None
    aa_monthly_emi_obligations: Optional[float] = None

    # GSTn-like cashflow
    gst_monthly_turnover_mean: Optional[float] = None
    gst_monthly_turnover_std: Optional[float] = None
    gst_filing_compliance_ratio: Optional[float] = None

    # Utilities and rent
    utility_on_time_ratio_12m: Optional[float] = None
    utility_disconnections_12m: Optional[int] = None
    rent_amount: Optional[float] = None
    rent_on_time_ratio_12m: Optional[float] = None

    # Bureau-lite
    bureau_thin_file_flag: Optional[int] = None
    bureau_enquiries_6m: Optional[int] = None
    bureau_active_tradelines: Optional[int] = None
    bureau_overdue_amount: Optional[float] = None


class PredictResponse(BaseModel):
    correlation_id: str
    decision: str
    decision_type: str
    pd_score: float
    rule_engine: Dict[str, Any]
    model_metadata: Dict[str, Any]
    shap_explanation: Dict[str, Any]


app = FastAPI(title="NTC Mortgage Credit Risk API", version="1.0.0")


logger.info("Initialising rule engine and training model on synthetic DPI data...")
rule_engine = RuleEngine()

_model_artifacts: Optional[ModelArtifacts] = None
_shap_artifacts: Optional[ShapArtifacts] = None


def _initialise_model_and_explainer() -> None:
    global _model_artifacts, _shap_artifacts
    if _model_artifacts is not None and _shap_artifacts is not None:
        return

    artifacts = train_model_with_synthetic_data(n_rows=SyntheticConfig().n_rows)
    _model_artifacts = artifacts

    raw = generate_synthetic_dataset(SyntheticConfig(n_rows=1000))
    X_raw, _ = engineer_features(raw, FeatureConfig())
    _shap_artifacts = build_shap_explainer(artifacts, X_raw.values)

    logger.info(
        "Model initialised: version=%s, metrics=%s",
        artifacts.model_version,
        artifacts.metrics,
    )


@app.on_event("startup")
def startup_event() -> None:
    _initialise_model_and_explainer()


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/predict-risk", response_model=PredictResponse)
def predict_risk(payload: ApplicantPayload) -> PredictResponse:
    correlation_id = str(uuid.uuid4())
    applicant_dict = payload.dict()

    rule_result = rule_engine.evaluate(applicant_dict)

    _initialise_model_and_explainer()
    assert _model_artifacts is not None
    assert _shap_artifacts is not None

    if not rule_result.passed and rule_result.decision == "RULE_REJECT":
        logger.info(
            "RULE_REJECT applicant correlation_id=%s reasons=%s",
            correlation_id,
            rule_result.reasons,
        )
        explanation_payload = {
            "model_version": _model_artifacts.model_version,
            "predicted_pd": None,
            "reason": "Application rejected by deterministic bank rules before ML scoring.",
            "rule_reasons": rule_result.reasons,
        }
        return PredictResponse(
            correlation_id=correlation_id,
            decision="Reject",
            decision_type="RULE",
            pd_score=0.0,
            rule_engine={
                "passed": rule_result.passed,
                "decision": rule_result.decision,
                "reasons": rule_result.reasons,
            },
            model_metadata={
                "model_version": _model_artifacts.model_version,
                "metrics": _model_artifacts.metrics,
            },
            shap_explanation=explanation_payload,
        )

    if not rule_result.passed and rule_result.decision == "RULE_REFER":
        logger.info(
            "RULE_REFER applicant correlation_id=%s reasons=%s",
            correlation_id,
            rule_result.reasons,
        )

    df_applicant = applicant_dict_to_dataframe(applicant_dict)
    feat_df, _ = engineer_features(df_applicant, FeatureConfig())

    proba = float(_model_artifacts.model.predict_proba(feat_df.values)[:, 1][0])

    if proba < 0.05:
        decision = "Approve"
    elif proba < 0.15:
        decision = "Review"
    else:
        decision = "Reject"

    shap_payload = explain_applicant(_model_artifacts, _shap_artifacts, feat_df)

    logger.info(
        "ML_DECISION correlation_id=%s decision=%s pd=%.4f rule=%s",
        correlation_id,
        decision,
        proba,
        rule_result.decision,
    )

    return PredictResponse(
        correlation_id=correlation_id,
        decision=decision,
        decision_type="ML" if rule_result.passed else "RULE+ML",
        pd_score=proba,
        rule_engine={
            "passed": rule_result.passed,
            "decision": rule_result.decision,
            "reasons": rule_result.reasons,
        },
        model_metadata={
            "model_version": _model_artifacts.model_version,
            "metrics": _model_artifacts.metrics,
        },
        shap_explanation=shap_payload,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

