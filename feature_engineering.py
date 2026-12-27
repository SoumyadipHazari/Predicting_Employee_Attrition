import pandas as pd
import numpy as np

"""
so the features that we have are --

- Psychological features -- burnout_score, engagement_score, perceived_ai_job_risk
- Workspace Satisfaction features -- manager_support_score, work_life_balance_score
- Workload features -- overtime_hours_per_weak, commute_minutes, business_travel_days_per_year, work_mode
- Carrer progression features -- years_since_promotion, years_at_company, job_level, total_working_years
- Financial satisfaction features -- monthly_income, salary_hike_pct, stock_option_level
- Employee performance features -- performance_rating, last_review_score, training_hours
""" 

def psychological_features(df: pd.DataFrame) -> pd.DataFrame:
    df["burnout_engagement_ratio"] = (df["burnout_score"]/df["engagement_score"].replace(0,np.nan))
    df["satisfaction"] = (df["engagement_score"]+df["manager_support_score"]+df["work_life_balance_score"]) / 3

    return df

def carrer_features(df: pd.DataFrame) -> pd.DataFrame:
    df["external_experience"] = (df["total_working_years"]-df["years_at_company"])
    df["tenure_exceeds_experience"] = (df["years_at_company"]>df["total_working_years"]).astype("int8")
    df["promotion_time_exceeds_tenure"] = (df["years_since_promotion"] > df["years_at_company"]).astype("int8")

    return df

def financial_features(df:pd.DataFrame) -> pd.DataFrame:
    df["income_per_job_level"] = (df["monthly_income"] / df["job_level"].replace(0, np.nan))
    return df

def feature_engineering(df:pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = psychological_features(df)
    df = carrer_features(df)
    df = financial_features(df)

    return df