import streamlit as st
import requests

API_URL = st.secrets.get("API_URL", "http://localhost:8000")
# API_URL = st.secrets["API_URL"] if "API_URL" in st.secrets else "http://localhost:8000"


st.title("Social Support - Demo Application")

with st.form("application"):
    name = st.text_input("Applicant name")
    uploaded = st.file_uploader("Attach documents (bank statement, ID, resume)", accept_multiple_files=True)
    submitted = st.form_submit_button("Submit Application")

if submitted:
    if not name or not uploaded:
        st.error("Please provide a name and at least one document.")
    else:
        files = [("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in uploaded]
        data = {"applicant_name": name}
        resp = requests.post(f"{API_URL}/apply", data=data, files=files, timeout=120)
        if resp.status_code != 200:
            st.error(f"API error: {resp.status_code} {resp.text}")
        else:
            res = resp.json()
            st.subheader("Model Recommendation")
            st.write("Eligibility (model):", "APPROVE" if res["model_pred"]==1 else "DECLINE")
            st.write("Model probabilities:", res["model_prob"])
            st.subheader("LLM Explanation & Suggestions")
            st.text(res["llm_response"])
            st.subheader("RAG contexts")
            for c in res["rag_contexts"]:
                st.markdown(f"- {c['text'][:300]} ... (score {c['score']:.3f})")
