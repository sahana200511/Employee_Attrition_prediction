import pandas as pd

def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Example domain features:
    if {"TotalWorkingYears", "YearsAtCompany"}.issubset(df.columns):
        df["AvgYearsPerCompany"] = df["TotalWorkingYears"].replace(0, 1) / (df["NumCompaniesWorked"].replace(0, 1))
    if {"MonthlyIncome", "Age"}.issubset(df.columns):
        df["IncomePerAge"] = df["MonthlyIncome"] / df["Age"].replace(0, 1)
    if {"DistanceFromHome", "EnvironmentSatisfaction"}.issubset(df.columns):
        df["FarAndUnsatisfied"] = (df["DistanceFromHome"] > df["DistanceFromHome"].median()).astype(int) & \
                                  (df["EnvironmentSatisfaction"] <= 2).astype(int)
    return df
