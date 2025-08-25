import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler

ENCODER_PATH = "models/encoders.pkl"
SCALER_PATH = "models/scaler.pkl"
SCHEMA_PATH = "models/schema.pkl"
COLUMNS_PATH = "models/columns.pkl"


def preprocess_data(df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
    """
    Encode categorical columns and scale numeric columns.
    Maintains training column order.
    """
    # Identify categorical and numeric columns
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

    if fit:
        # ----- Encode categorical -----
        encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        joblib.dump(encoders, ENCODER_PATH)

        # ----- Scale numeric -----
        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols])
        joblib.dump(scaler, SCALER_PATH)

        # ----- Save schema & column info -----
        joblib.dump(list(df.columns), SCHEMA_PATH)
        joblib.dump({"num": num_cols, "cat": cat_cols}, COLUMNS_PATH)

    else:
        # ----- Load saved encoders & columns -----
        col_info = joblib.load(COLUMNS_PATH)
        saved_num_cols, saved_cat_cols = col_info["num"], col_info["cat"]
        encoders = joblib.load(ENCODER_PATH)
        scaler = joblib.load(SCALER_PATH)
        schema_cols = joblib.load(SCHEMA_PATH)

        # Ensure missing columns exist
        for col in saved_cat_cols:
            if col not in df.columns:
                df[col] = "missing"
        for col in saved_num_cols:
            if col not in df.columns:
                df[col] = 0

        # Encode categorical safely
        for col in saved_cat_cols:
            le = encoders.get(col, None)
            if le is not None:
                df[col] = df[col].map(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )
            else:
                df[col] = -1  # fallback if encoder not found

        # Scale numeric
        df[saved_num_cols] = scaler.transform(df[saved_num_cols])

        # Reorder columns according to schema
        df = df.reindex(columns=schema_cols, fill_value=0)

    return df
