import joblib
import pandas as pd

# Load model
model = joblib.load("models/model.pkl")

def predict_student(data_dict):
    df = pd.DataFrame([data_dict])
    prediction = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]

    return prediction, prob