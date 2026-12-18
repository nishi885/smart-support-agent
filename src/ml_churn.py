import os
import joblib
import pandas as pd

MODEL_PATH = "models/churn_model.pkl"

_model = None
if os.path.exists(MODEL_PATH):
    _model = joblib.load(MODEL_PATH)

def predict_churn(
    days_inactive: int,
    returns: int = 0,
    tickets: int = 0,
    tenure_months: int = 6,
    satisfaction_score: int = 2
) -> str:
    """
    Predicts customer churn risk using the real Kaggle-trained Random Forest model.
    Maps incoming agent telemetry to the trained model's feature schema.
    """
    if _model is None:
        return "Model not trained yet. Run: python -m src.train_churn"


    complain_flag = 1 if tickets > 0 else 0
   
    estimated_orders = max(1, returns + 1)

    input_df = pd.DataFrame([{
        "days_inactive": days_inactive,
        "order_count": estimated_orders,
        "tickets": complain_flag,
        "tenure_months": tenure_months,
        "satisfaction_score": satisfaction_score
    }])

    prob = float(_model.predict_proba(input_df)[0][1])

    if prob >= 0.50:
        return f"High Risk of Churn (Probability: {prob:.1%}) — Trigger Priority Retention!"
    elif prob >= 0.30:
        return f"Moderate Risk of Churn (Probability: {prob:.1%}) — Monitor & Assist."
    else:
        return f"Low Risk of Churn (Probability: {prob:.1%}) — Standard Handling."