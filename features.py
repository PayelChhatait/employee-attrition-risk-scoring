import pandas as pd
import numpy as np

def add_employee_ids(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "EmployeeID" not in d.columns:
        d.insert(0, "EmployeeID", [f"PAN-{1001 + i}" for i in range(len(d))])
    return d

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    d = add_employee_ids(df)
    # 1. Income-to-experience ratio (adjusted by +1 to prevent zero division)
    d["IncomeToExperienceRatio"] = d["MonthlyIncome"] / (d["TotalWorkingYears"] + 1)
    # 2. Promotion delay indicators
    d["PromotionDelayRatio"] = d["YearsSinceLastPromotion"] / (d["YearsAtCompany"] + 1)
    d["PromotionStagnantFlag"] = (
        (d["YearsAtCompany"] >= 3) & (d["YearsSinceLastPromotion"] >= 3)
    ).astype(int)
    # 3. Engagement composite score (mean of 1-4 behavioral ratings)
    d["EngagementCompositeScore"] = (
        d["JobSatisfaction"]
        + d["EnvironmentSatisfaction"]
        + d["RelationshipSatisfaction"]
        + d["JobInvolvement"]
        + d["WorkLifeBalance"]
    ) / 5.0
    # 4. Workload stress flag
    d["WorkloadStressFlag"] = (
        (d["OverTime"] == "Yes")
        & ((d["WorkLifeBalance"] <= 2) | (d["JobSatisfaction"] <= 2))
    ).astype(int)
    return d

def assign_risk_category(prob: float, low_thresh: float = 0.30, high_thresh: float = 0.60) -> str:
    if prob < low_thresh:
        return "Low Risk"
    elif prob <= high_thresh:
        return "Medium Risk"
    return "High Risk"

def generate_reason_codes(row: pd.Series) -> str:
    reasons = []
    if row.get("OverTime") == "Yes":
        reasons.append("Frequent Overtime")
    if row.get("WorkloadStressFlag", 0) == 1:
        reasons.append("High Workload Stress")
    if row.get("BusinessTravel") == "Travel_Frequently":
        reasons.append("Frequent Business Travel")
    if row.get("EngagementCompositeScore", 3.0) < 2.4:
        reasons.append("Low Composite Engagement (<2.4/4)")
    if row.get("MonthlyIncome", 5000) < 3500:
        reasons.append("Below-Median Monthly Income")
    if row.get("StockOptionLevel", 1) == 0:
        reasons.append("Zero Equity/Stock Options")
    if row.get("PromotionStagnantFlag", 0) == 1:
        reasons.append("Promotion Stagnation (>=3 yrs)")
    if row.get("TotalWorkingYears", 5) <= 2:
        reasons.append("Early-Career Tenure (<=2 yrs)")
    if row.get("JobRole") in ["Sales Representative", "Laboratory Technician", "Human Resources"]:
        reasons.append(f"High-Turnover Role ({row.get('JobRole')})")
    if not reasons:
        reasons.append("Baseline Organizational Profile")
    return " | ".join(reasons[:4])
