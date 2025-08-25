import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib

from .config import Config
from .data import load_raw
from .preprocess import basic_clean
from .utils.logger import get_logger

logger = get_logger(__name__)
cfg = Config()

def eda_and_business_insights():
    df = load_raw(cfg)
    df = basic_clean(df)

    Path(cfg.figures_dir).mkdir(parents=True, exist_ok=True)

    # 1) Class balance
    plt.figure()
    df["Attrition"].value_counts().plot(kind="bar")
    plt.title("Attrition Class Balance (0=No, 1=Yes)")
    plt.tight_layout()
    plt.savefig(cfg.figures_dir / "class_balance.png", dpi=150)
    plt.close()

    # 2) Salary vs Attrition
    plt.figure()
    sns.boxplot(x="Attrition", y="MonthlyIncome", data=df)
    plt.title("MonthlyIncome vs Attrition")
    plt.tight_layout()
    plt.savefig(cfg.figures_dir / "income_vs_attrition.png", dpi=150)
    plt.close()

    # 3) Age distribution split
    plt.figure()
    df[df["Attrition"]==1]["Age"].plot(kind="hist", alpha=0.6)
    df[df["Attrition"]==0]["Age"].plot(kind="hist", alpha=0.6)
    plt.legend(["Attrition=Yes", "Attrition=No"])
    plt.title("Age Distribution by Attrition")
    plt.tight_layout()
    plt.savefig(cfg.figures_dir / "age_distribution.png", dpi=150)
    plt.close()

    # 4) Tenure vs Attrition
    if "YearsAtCompany" in df.columns:
        plt.figure()
        sns.boxplot(x="Attrition", y="YearsAtCompany", data=df)
        plt.title("YearsAtCompany vs Attrition")
        plt.tight_layout()
        plt.savefig(cfg.figures_dir / "tenure_vs_attrition.png", dpi=150)
        plt.close()

    # 5) Department Attrition rate
    if "Department" in df.columns:
        rate = df.groupby("Department")["Attrition"].mean().sort_values(ascending=False)
        plt.figure(figsize=(6,3))
        rate.plot(kind="bar")
        plt.ylabel("Attrition Rate")
        plt.title("Attrition Rate by Department")
        plt.tight_layout()
        plt.savefig(cfg.figures_dir / "dept_attrition_rate.png", dpi=150)
        plt.close()

    # Business insights (write quick narrative)
    insights = [
        "1) Class imbalance: 'No' significantly outweighs 'Yes' — use class_weight or resampling.",
        "2) Lower MonthlyIncome correlates with higher attrition risk.",
        "3) Early-career employees show higher churn (lower YearsAtCompany, lower Age).",
        "4) Certain Departments/JobRoles exhibit higher attrition — target retention there.",
        "5) Consider policies around WorkLifeBalance, EnvironmentSatisfaction, and Overtime.",
    ]
    with open("reports/business_insights.txt", "w") as f:
        f.write("\n".join(insights))
    logger.info("Business insights written to reports/business_insights.txt")

def check_saved_model_metrics():
    cfg_path = cfg.metrics_path
    if not cfg_path.exists():
        logger.warning("No metrics found; run training first.")
        return
    with open(cfg_path) as f:
        print(json.load(f))

if __name__ == "__main__":
    eda_and_business_insights()
    check_saved_model_metrics()
