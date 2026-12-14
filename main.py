from fastapi import FastAPI
from schemas import (
    EssayRequest,
    GraderResponse,
    BatchEssayRequest,
    BatchGraderResponse,
)
from grader import grade_essay, grade_essay_batch

app = FastAPI(
    title="Hybrid Essay Grader API",
    description="API untuk koreksi esai otomatis menggunakan Rule-based keyword matching dan LSA.",
    version="1.0.0"
)

@app.api_route("/", methods=["GET", "HEAD"])
def read_root():
    return {"message": "Welcome to Hybrid Essay Grader API"}

@app.post("/grade", response_model=GraderResponse)
def grade_endpoint(request: EssayRequest):
    return grade_essay(request)

@app.post("/grade-batch", response_model=BatchGraderResponse)
def grade_batch_endpoint(request: BatchEssayRequest):
    return grade_essay_batch(request)

