from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List,Optional

from .predict import predict_single, predict_batch
from .db import SessionLocal, PredictionLog, creat_tables

app = FastAPI(title="Credit Risk API", version="1.0")

# Allow Streamlit to access the Local Host API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# Create database tables
@app.on_event("startup")
def on_startup():
    creat_tables()

class Record(BaseModel):
    loan_amnt: float
    annual_inc: float
    dti: float
    int_rate: float # Ex : "13.56%"
    # more features can be added here

class BatchRecords(BaseModel):
    records: List[Record]

@app.get("/health")
def health(): return {"status": "ok"}

@app.post("/predict")
def predict_api(record: Record):
    data = record.model_dump()
    result = predict_single(data)

    # save to DB
    db = SessionLocal()
    db_log = PredictionLog(
        loan_amnt=data.get("loan_amnt"),
        annual_inc=data.get("annual_inc"),
        dti=data.get("dti"),
        int_rate=data.get("int_rate"),
        risk_score=result["risk_score"],
        is_high_risk=int(result["is_high_risk"])
    )
    db.add(db_log); db.commit(); db.commit(); db.close()
    return result

@app.post("/predict_batch")
def predict_batch_api(batch: BatchRecords):
    data = [r.model_dump() for r in batch.records]
    results = predict_batch(data)
    # did not save batch to DB for simplicity can be added if needed
    return {"results": results}