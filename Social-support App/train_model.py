import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import os

def gen_synthetic(n=2000, seed=42):
    rng = np.random.RandomState(seed)
    income = rng.normal(6000, 3000, n).clip(200, 40000)  # monthly AED
    family_size = rng.randint(1, 8, n)
    employment_years = rng.randint(0, 30, n)
    assets = rng.normal(20000, 50000, n).clip(0, 1_000_000)
    liabilities = rng.normal(5000, 15000, n).clip(0, 500_000)
    credit_score = rng.normal(650, 70, n).clip(300, 850)
    age = rng.randint(18, 70, n)
    # simple rule to generate label:
    score = (
        (income < 4000).astype(int) * 2 +
        (family_size >= 4).astype(int) * 1 +
        (assets < 5000).astype(int) * 1 +
        (credit_score < 600).astype(int) * 1 -
        (employment_years > 2).astype(int) * 1
    )
    eligible = (score >= 2).astype(int)
    df = pd.DataFrame({
        "income": income, "family_size": family_size,
        "employment_years": employment_years, "assets": assets,
        "liabilities": liabilities, "credit_score": credit_score,
        "age": age, "eligible": eligible
    })
    return df

def train():
    df = gen_synthetic(3000)
    X = df.drop(columns=["eligible"])
    y = df["eligible"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1))
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    print(classification_report(y_test, y_pred))
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipe, "models/eligibility_model.joblib")
    print("Saved model to models/eligibility_model.joblib")

if __name__ == "__main__":
    train()