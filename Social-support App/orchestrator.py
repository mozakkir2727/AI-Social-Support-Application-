import joblib
from extractor import summarize_documents
from rag_index import RAGIndex
from llm_client import LLMClient
import numpy as np
import os
from datetime import datetime

MODEL_PATH = os.getenv("ELIGIBILITY_MODEL", "models/eligibility_model.joblib")

class AgentOrchestrator:
    def __init__(self, qdrant_url="http://localhost:6333"):
        self.model = joblib.load(MODEL_PATH)
        self.rag = RAGIndex(qdrant_url=qdrant_url)
        self.llm = LLMClient()

    def extract_and_prepare(self, files):
        # files: list of (filename, bytes)
        docs = summarize_documents(files)
        # simple extraction for structured features
        # try to get numeric values from parsed bank statement etc.
        features = {}
        # naive feature extraction; production: robust parsers & mapping
        for name, doc in docs.items():
            if "bank" in name.lower():
                amt_samples = doc["parsed"].get("amount_samples", [])
                if amt_samples:
                    # convert first amount to float
                    v = amt_samples[0].replace(",", "")
                    try:
                        features["monthly_income"] = float(v)
                    except:
                        pass
            if "emirates" in name.lower():
                features["emirates_id"] = doc["parsed"].get("emirates_id")
        # fallback defaults
        features.setdefault("monthly_income", 3000)
        features.setdefault("family_size", 3)
        features.setdefault("employment_years", 1)
        features.setdefault("assets", 1000)
        features.setdefault("liabilities", 500)
        features.setdefault("credit_score", 650)
        features.setdefault("age", 35)
        return docs, features

    def run_eligibility(self, features):
        # features is dict -> convert to model input order
        X = np.array([[
            features.get("monthly_income"),
            features.get("family_size"),
            features.get("employment_years"),
            features.get("assets"),
            features.get("liabilities"),
            features.get("credit_score"),
            features.get("age")
        ]])
        pred = self.model.predict(X)[0]
        prob = self.model.predict_proba(X)[0].tolist()
        return int(pred), prob

    def prepare_prompt(self, docs, features, eligibility_pred, rag_contexts):
        prompt = []
        prompt.append("You are an assessor assistant for a government social support program.")
        prompt.append(f"Applicant features: {features}")
        prompt.append(f"Model eligibility recommendation: {'APPROVE' if eligibility_pred==1 else 'DECLINE'}")
        prompt.append("Relevant documents and context (from knowledge base):")
        for i, ctx in enumerate(rag_contexts):
            prompt.append(f"[Context {i+1}] {ctx['text'][:1000]}")
        prompt.append("Please provide:\n1) Final recommendation (Approve / Soft-decline / Refer for manual review)\n2) Short explanation for the decision\n3) Suggested enablement recommendations (training, job matching, programs) if applicable\nUse concise bullet points.")
        return "\n\n".join(prompt)

    def orchestrate(self, file_objs, applicant_id=None):
        docs, features = self.extract_and_prepare(file_objs)
        pred, prob = self.run_eligibility(features)
        # get RAG context (e.g., top 3 results for "eligibility criteria" or applicant query)
        query_text = f"eligibility criteria for social support given income {features.get('monthly_income')}"
        contexts = self.rag.query(query_text, top_k=3)
        prompt = self.prepare_prompt(docs, features, pred, contexts)
        llm_resp = self.llm.generate(prompt, max_tokens=512, temperature=0.0)
        result = {
            "applicant_id": applicant_id or f"app-{datetime.utcnow().isoformat()}",
            "features": features,
            "model_pred": pred,
            "model_prob": prob,
            "rag_contexts": contexts,
            "llm_response": llm_resp
        }
        # store to DB / audit (left as exercise)
        return result