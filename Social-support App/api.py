from fastapi import FastAPI, UploadFile, File, Form
from orchestrator import AgentOrchestrator
from typing import List
import uvicorn

app = FastAPI(title="Social Support Orchestrator API")
orch = AgentOrchestrator(qdrant_url="http://localhost:6333")

@app.post("/apply")
async def apply(applicant_name: str = Form(...), files: List[UploadFile] = File(...)):
    # read files into bytes
    file_objs = []
    for f in files:
        b = await f.read()
        file_objs.append((f.filename, b))
    result = orch.orchestrate(file_objs, applicant_id=applicant_name)
    return result

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
