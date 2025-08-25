import pandas as pd
import joblib
from src.preprocess import preprocess_data
from src.utils.logger import setup_logger

MODEL_PATH = "models/model.pkl"

# Mapping for categorical values
CATEGORY_MAPPING = {
    "BusinessTravel": {
        'Travel_Rarely': 0,
        'Travel_Frequently': 1,
        'Non-Travel': 2
    },
    "Department": {
        'Sales': 0,
        'Research & Development': 1,
        'Human Resources': 2
    },
    "EducationField": {
        'Life Sciences': 0,
        'Other': 1,
        'Medical': 2,
        'Marketing': 3,
        'Technical Degree': 4,
        'Human Resources': 5
    },
    "Gender": {
        'Female': 0,
        'Male': 1
    },
    "JobRole": {
        'Sales Executive': 0,
        'Research Scientist': 1,
        'Laboratory Technician': 2,
        'Manufacturing Director': 3,
        'Healthcare Representative': 4,
        'Manager': 5,
        'Sales Representative': 6,
        'Research Director': 7,
        'Human Resources': 8
    },
    "MaritalStatus": {
        'Single': 0,
        'Married': 1,
        'Divorced': 2
    }
}


def predict(new_data: pd.DataFrame):
    # Load trained model
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully.")  # Debug statement

    # Map categorical values to numeric
    for column, mapping in CATEGORY_MAPPING.items():
        if column in new_data.columns:
            new_data[column] = new_data[column].map(mapping)

    # Preprocess new data using saved encoders & scaler
    X_new = preprocess_data(new_data, fit=False)
    print("Data preprocessed successfully.")  # Debug statement

    # Predict
    preds = model.predict(X_new)
    print("Predictions made successfully.")  # Debug statement
    return preds


if __name__ == "__main__":
    # Example inference
    setup_logger()
    data = {
        "Age": [29],
        "BusinessTravel": ["Travel_Rarely"],
        "Department": ["Research & Development"],
        "DistanceFromHome": [10],
        "Education": [3],
        "EducationField": ["Life Sciences"],
        "Gender": ["Male"],
        "JobRole": ["Research Scientist"],
        "MaritalStatus": ["Single"],
        "MonthlyIncome": [4000],
    }
    df = pd.DataFrame(data)
    predictions = predict(df)
    print("Prediction:", predictions)
