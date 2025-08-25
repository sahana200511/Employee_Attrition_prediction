from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    raw_csv: Path = Path("data/data_raw/WA_Fn-UseC_-HR-Employee-Attrition.csv")
    processed_csv: Path = Path("data/data_processed/attrition_processed.csv")
    model_path: Path = Path("models/attrition_model.joblib")
    metrics_path: Path = Path("reports/metrics.json")
    feature_importances_csv: Path = Path("reports/feature_importances.csv")
    figures_dir: Path = Path("reports/figures")

    target: str = "Attrition"  # Yes/No (we will map Yes->1, No->0)
