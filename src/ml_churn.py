import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

MODEL_PATH = "models/churn_model.pkl"

def train_churn_model():
    # Dummy dataset: customer behavior
    data = pd.DataFrame({
        'days_inactive': [5, 60, 12, 90, 3, 45, 75, 10, 85, 2],
        'returns': [0, 4, 1, 5, 0, 3, 4, 0, 6, 0],
        'tickets': [1, 6, 2, 8, 0, 5, 7, 1, 9, 0],
        'churn': [0, 1, 0, 1, 0, 1, 1, 0, 1, 0]
    })
    
    X = data[['days_inactive', 'returns', 'tickets']]
    y = data['churn']
    
    model = RandomForestClassifier(n_estimators=20, random_state=42)
    model.fit(X, y)
    
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("ML Churn Model trained and saved!")

def predict_churn(days_inactive: int, returns: int, tickets: int) -> str:
    if not os.path.exists(MODEL_PATH):
        train_churn_model()
        
    model = joblib.load(MODEL_PATH)
    pred = model.predict([[days_inactive, returns, tickets]])[0]
    return "High Risk (Churn)" if pred == 1 else "Loyal Customer"

if __name__ == "__main__":
    train_churn_model()
    print("Test Prediction:", predict_churn(55, 4, 6))