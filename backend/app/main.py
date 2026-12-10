from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.predictor import load_model_bundle, predict_stroke
from app.rag import ask_rag, get_document_store

app = FastAPI(
    title="Stroke Risk Advisor AI API",
    description="FastAPI backend serving the stroke risk ML model and Haystack+Chroma RAG pipeline.",
    version="0.1.0",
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


@app.get("/health")
def health_check() -> dict[str, object]:
    _, metadata = load_model_bundle()
    doc_count = get_document_store().count_documents()
    return {
        "status": "ok",
        "model_loaded": metadata.get("model_name", "unknown"),
        "rag_chunks_indexed": doc_count,
    }


@app.post("/predict", response_model=StrokePredictionResponse)
def predict_endpoint(payload: StrokePredictionRequest) -> dict[str, object]:
    try:
        return predict_stroke(payload.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/rag/query", response_model=RAGQueryResponse)
def rag_query_endpoint(payload: RAGQueryRequest) -> dict[str, object]:
    try:
        return ask_rag(question=payload.question, top_k=payload.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc