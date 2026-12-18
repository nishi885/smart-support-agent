import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

os.makedirs("models", exist_ok=True)

KAGGLE_EXCEL_PATH = "data/E Commerce Dataset.xlsx"
MODEL_PATH = "models/churn_model.pkl"
METRICS_PATH = "models/ml_metrics.json"

def load_kaggle_dataset() -> pd.DataFrame:
    if not os.path.exists(KAGGLE_EXCEL_PATH):
        raise FileNotFoundError(
            f"Kaggle file nahi mili: {KAGGLE_EXCEL_PATH}. "
            "Please download 'E Commerce Dataset.xlsx' from Kaggle and put it in data/ folder."
        )
    
    print(f"Loading real Kaggle dataset from {KAGGLE_EXCEL_PATH}...")
    df = pd.read_excel(KAGGLE_EXCEL_PATH, sheet_name="E Comm")
    
    df_clean = pd.DataFrame({
        "days_inactive": df["DaySinceLastOrder"],
        "order_count": df["OrderCount"],
        "tickets": df["Complain"],
        "tenure_months": df["Tenure"],
        "satisfaction_score": df["SatisfactionScore"],
        "churn": df["Churn"]
    })
    
    for col in ["days_inactive", "order_count", "tenure_months"]:
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        
    df_clean = df_clean.dropna()
    print(f"Loaded {len(df_clean)} real customer records! Churn Rate: {df_clean['churn'].mean():.2%}")
    return df_clean

def train_and_evaluate():
    df = load_kaggle_dataset()
    
    features = ["days_inactive", "order_count", "tickets", "tenure_months", "satisfaction_score"]
    X = df[features]
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "dataset_source": "Kaggle E-Commerce Customer Churn Dataset (5,630 records)",
        "dataset_rows": int(len(df)),
        "churn_rate": round(float(y.mean()), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "feature_importance": dict(zip(features, [round(float(x), 4) for x in model.feature_importances_]))
    }

    joblib.dump(model, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)

    print("\n--- REAL KAGGLE DATASET MODEL EVALUATION ---")
    print(f"ROC-AUC Score : {metrics['roc_auc']:.4f}")
    print(f"Recall (Churn): {metrics['recall']:.4f}")
    print(f"Precision     : {metrics['precision']:.4f}")
    print(f"F1-Score      : {metrics['f1_score']:.4f}")
    print(f"Saved trained model to: {MODEL_PATH}")

if __name__ == "__main__":
    train_and_evaluate()