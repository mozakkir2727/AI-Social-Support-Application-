from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse
import joblib
import numpy as np
import pandas as pd

app = FastAPI()

# Load the trained pipeline
model = joblib.load("models/eligibility_model.joblib")

@app.post("/apply")
async def apply(
    applicant_name: str = Form(...),
    files: list[UploadFile] = []
):
   
    # --- Dummy feature vector for demo ---
    sample = pd.DataFrame([{
        "income": 5000,
        "family_size": 3,
        "employment_years": 5,
        "assets": 15000,
        "liabilities": 3000,
        "credit_score": 650,
        "age": 35,
    }])

    pred = int(model.predict(sample)[0])
    proba = model.predict_proba(sample)[0].tolist()

    return JSONResponse({
        "model_pred": pred,
        "model_prob": proba,
        "llm_response": (
            f"Hello {applicant_name}, this is a placeholder explanation. "
            "In a real app, an LLM would summarize why the model decided this way."
        ),
        "rag_contexts": []
    })
