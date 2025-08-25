# Employee Attrition Prediction System

A machine learning system that predicts whether an employee is likely to leave the company based on various factors.

## Features

- **Machine Learning Model**: Random Forest classifier trained on employee data
- **REST API**: FastAPI backend for making predictions
- **Web Frontend**: Simple HTML interface for inputting employee data and viewing predictions

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the API server:
```bash
python run_api.py
```

3. Open `index.html` in your web browser

## Usage

1. Start the API server (runs on http://localhost:8000)
2. Open the `index.html` file in a web browser
3. Fill in the employee details:
   - Age
   - Business Travel frequency
   - Department
   - Distance from Home
   - Education level
   - Education Field
   - Gender
   - Job Role
   - Marital Status
   - Monthly Income

4. Click "Predict" to see if the employee is likely to leave

## API Endpoints

- `GET /` - Health check
- `POST /predict` - Make attrition prediction

## Project Structure

```
├── data/                 # Dataset files
├── models/              # Trained models and encoders
├── notebooks/           # Jupyter notebooks for analysis
├── src/                 # Source code
│   ├── api.py          # FastAPI application
│   ├── infer.py        # Inference module
│   ├── preprocess.py   # Data preprocessing
│   ├── train.py        # Model training
│   └── utils/          # Utility modules
├── index.html          # Frontend interface
├── requirements.txt    # Python dependencies
└── run_api.py         # API server runner
```

## Model Details

The system uses a Random Forest classifier trained on employee data to predict attrition. The model considers various factors including demographics, job satisfaction, and compensation.



file:///D:/OneDrive%20-%201CloudHub/Desktop/employee_attrition_prediction/index.html