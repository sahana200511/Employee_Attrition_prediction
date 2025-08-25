import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from src.preprocess import preprocess_data

MODEL_PATH = "models/model.pkl"


def train_model(data_path: str):
    # Load dataset
    df = pd.read_csv(data_path)

    # Separate target
    target = "Attrition"  # Change this if your target column is different
    X = df.drop(columns=[target])
    y = df[target]

    # Preprocess
    X_processed = preprocess_data(X, fit=True)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42
    )

    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, MODEL_PATH)

    # Evaluate
    y_pred = model.predict(X_test)
    print("Classification Report:\n", classification_report(y_test, y_pred))


if __name__ == "__main__":
    train_model("data/processed.csv")  # <-- replace with your dataset path
