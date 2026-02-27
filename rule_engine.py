from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class RuleResult:
    passed: bool
    decision: str  # "RULE_REJECT" | "RULE_ACCEPT" | "RULE_REFER"
    reasons: List[str]


class RuleEngine:
    """
    Deterministic rule layer that simulates bank hard guardrails.

    This layer must be evaluated BEFORE any ML scoring and should be clearly
    separated from the model. It is deliberately conservative to protect the
    bank from extreme risk profiles and fraud-like patterns.
    """

    def __init__(
        self,
        max_dti: float = 0.7,
        max_rent_to_income: float = 0.5,
        min_months_in_job: int = 6,
        max_overdraws: int = 8,
        min_utility_on_time: float = 0.6,
        min_rent_on_time: float = 0.6,
        max_bureau_overdue_amount: float = 150000.0,
    ):
        self.max_dti = max_dti
        self.max_rent_to_income = max_rent_to_income
        self.min_months_in_job = min_months_in_job
        self.max_overdraws = max_overdraws
        self.min_utility_on_time = min_utility_on_time
        self.min_rent_on_time = min_rent_on_time
        self.max_bureau_overdue_amount = max_bureau_overdue_amount

    def _compute_simple_ratios(self, payload: Dict) -> Tuple[float, float]:
        income = float(payload.get("monthly_income", 0.0)) or 1.0
        total_emi = float(payload.get("aa_monthly_emi_obligations", 0.0))
        rent_amount = float(payload.get("rent_amount", 0.0))

        dti = total_emi / income
        rent_to_income = rent_amount / income
        return dti, rent_to_income

    def evaluate(self, applicant: Dict) -> RuleResult:
        """
        Evaluate deterministic rules. No model logic should appear here.
        """
        reasons: List[str] = []

        dti, rent_to_income = self._compute_simple_ratios(applicant)

        if dti > self.max_dti:
            reasons.append(f"DTI too high: {dti:.2f} > {self.max_dti}")

        if rent_to_income > self.max_rent_to_income:
            reasons.append(
                f"Rent-to-Income too high: {rent_to_income:.2f} > {self.max_rent_to_income}"
            )

        months_in_job = int(applicant.get("months_in_job", 0) or 0)
        if months_in_job < self.min_months_in_job:
            reasons.append(
                f"Insufficient job stability: {months_in_job} < {self.min_months_in_job} months"
            )

        num_overdraws = int(applicant.get("aa_num_overdraws", 0) or 0)
        if num_overdraws > self.max_overdraws:
            reasons.append(
                f"Excessive account overdraws: {num_overdraws} > {self.max_overdraws}"
            )

        utility_on_time = float(applicant.get("utility_on_time_ratio_12m", 1.0))
        if utility_on_time < self.min_utility_on_time:
            reasons.append(
                f"Poor utility payment discipline: {utility_on_time:.2f} < {self.min_utility_on_time}"
            )

        rent_on_time = float(applicant.get("rent_on_time_ratio_12m", 1.0))
        if rent_on_time < self.min_rent_on_time:
            reasons.append(
                f"Poor rent payment discipline: {rent_on_time:.2f} < {self.min_rent_on_time}"
            )

        bureau_overdue = float(applicant.get("bureau_overdue_amount", 0.0))
        if bureau_overdue > self.max_bureau_overdue_amount:
            reasons.append(
                f"Overdue exposure too high: {bureau_overdue:.0f} > {self.max_bureau_overdue_amount:.0f}"
            )

        # Thin-file applicants with almost no AA or GST footprint can be referred for manual review.
        thin_file_flag = int(applicant.get("bureau_thin_file_flag", 0) or 0)
        gst_turnover = float(applicant.get("gst_monthly_turnover_mean", 0.0))
        aa_balance = float(applicant.get("aa_avg_monthly_balance", 0.0))

        refer_reasons: List[str] = []
        if thin_file_flag == 1 and gst_turnover <= 0 and aa_balance <= 0:
            refer_reasons.append(
                "No reliable financial footprint for thin-file applicant – route to manual review"
            )

        if reasons:
            return RuleResult(passed=False, decision="RULE_REJECT", reasons=reasons)

        if refer_reasons:
            return RuleResult(passed=False, decision="RULE_REFER", reasons=refer_reasons)

        return RuleResult(passed=True, decision="RULE_ACCEPT", reasons=[])


__all__ = ["RuleEngine", "RuleResult"]

