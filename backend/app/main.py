from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agent import run_stroke_agent
from app.database import (
    check_db_connection,
    count_assessments,
    list_assessments,
    log_interaction,
)
from app.predictor import load_model_bundle, predict_stroke
from app.rag import ask_rag, get_document_store

app = FastAPI(
    title="Stroke Risk Advisor AI API",
    description=(
        "FastAPI backend integrating the stroke risk ML model, Haystack+Chroma RAG pipeline, "
        "Haystack AI Agent, and MongoDB persistence."
    ),
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class StrokePredictionRequest(BaseModel):
    gender: Literal["Male", "Female"]
    age: float = Field(..., ge=0.0, le=120.0)
    hypertension: Literal[0, 1]
    heart_disease: Literal[0, 1]
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    Residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(..., gt=0.0, le=600.0)
    bmi: float = Field(..., gt=0.0, le=120.0)
    smoking_status: Literal["formerly smoked", "never smoked", "smokes", "Unknown"]

    model_config = {
        "json_schema_extra": {
            "example": {
                "gender": "Male",
                "age": 72.0,
                "hypertension": 1,
                "heart_disease": 1,
                "ever_married": "Yes",
                "work_type": "Private",
                "Residence_type": "Urban",
                "avg_glucose_level": 215.5,
                "bmi": 32.4,
                "smoking_status": "formerly smoked",
            }
        }
    }


class StrokePredictionResponse(BaseModel):
    stroke_probability: float
    predicted_class: int
    risk_level: str
    decision_threshold: float
    model_name: str


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=10)

    model_config = {
        "json_schema_extra": {
            "example": {
                "question": "How does high blood pressure affect stroke risk and how can I prevent a stroke?",
                "top_k": 4,
            }
        }
    }


class RAGSourceItem(BaseModel):
    source: str
    page: int
    cosine_distance: float | None
    excerpt: str


class RAGQueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[RAGSourceItem]


class AgentChatRequest(BaseModel):
    message: str = Field(
        default="Please assess this patient's stroke risk, provide guideline-backed prevention advice, and save the assessment record.",
        min_length=3,
        max_length=2000,
    )
    patient_data: StrokePredictionRequest | None = None


class ToolTraceItem(BaseModel):
    tool: str
    arguments: dict[str, Any]
    result_preview: str
    error: bool


class AgentChatResponse(BaseModel):
    answer: str
    tool_trace: list[ToolTraceItem]
    prediction: dict[str, Any] | None = None
    saved_record_id: str | None = None


@app.get("/health")
def health_check() -> dict[str, object]:
    _, metadata = load_model_bundle()
    doc_count = get_document_store().count_documents()
    mongo_ok = check_db_connection()
    return {
        "status": "ok",
        "model_loaded": metadata.get("model_name", "unknown"),
        "rag_chunks_indexed": doc_count,
        "mongodb_connected": mongo_ok,
        "saved_assessments": count_assessments() if mongo_ok else 0,
    }


@app.post("/predict", response_model=StrokePredictionResponse)
def predict_endpoint(payload: StrokePredictionRequest) -> dict[str, object]:
    try:
        req_dict = payload.model_dump()
        res = predict_stroke(req_dict)
        log_interaction("/predict", req_dict, res)
        return res
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/rag/query", response_model=RAGQueryResponse)
def rag_query_endpoint(payload: RAGQueryRequest) -> dict[str, object]:
    try:
        res = ask_rag(question=payload.question, top_k=payload.top_k)
        log_interaction("/rag/query", payload.model_dump(), res)
        return res
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/agent/chat", response_model=AgentChatResponse)
def agent_chat_endpoint(payload: AgentChatRequest) -> dict[str, object]:
    try:
        patient_dict = payload.patient_data.model_dump() if payload.patient_data else None
        res = run_stroke_agent(user_message=payload.message, patient_data=patient_dict)
        log_interaction("/agent/chat", payload.model_dump(), res)
        return res
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/records")
def get_records_endpoint(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    if not check_db_connection():
        raise HTTPException(status_code=503, detail="MongoDB is not reachable.")
    records = list_assessments(limit=limit)
    return {"count": len(records), "records": records}