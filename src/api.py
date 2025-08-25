from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
from src.infer import predict

app = FastAPI(title="Employee Attrition Prediction API")

# Add CORS middleware to allow requests from the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

from fastapi.staticfiles import StaticFiles

# Serve static files
app.mount("/", StaticFiles(directory=".", html=True), name="static")

class EmployeeData(BaseModel):
    age: int
    businessTravel: str
    department: str
    distanceFromHome: int
    education: int
    educationField: str
    gender: str
    jobRole: str
    maritalStatus: str
    monthlyIncome: float

@app.get("/")
def root():
    return {"message": "Employee Attrition Prediction API is running!"}

@app.post("/predict")
def predict_attrition(data: EmployeeData):
    # Convert the input data to a DataFrame
    df = pd.DataFrame([data.dict()])
    
    # Make prediction using the existing inference module
    prediction_result = predict(df)
    
    # Return the prediction result
    return {"prediction": "Yes" if prediction_result[0] == 1 else "No"}
