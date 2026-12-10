import json
from functools import lru_cache
from typing import Annotated, Any, Literal

import requests
from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage
from haystack.tools import tool

from app.config import SELF_API_URL
from app.database import insert_assessment
from app.predictor import predict_stroke
from app.rag import build_llm, retrieve_guidelines


AGENT_SYSTEM_PROMPT = """You are the Stroke Risk Advisor AI Agent.
Your job is to help users assess stroke risk, retrieve evidence-based clinical prevention guidance, and save structured assessment records.

You have three tools:
1. `predict_stroke_risk`: Calls the FastAPI ML prediction endpoint to calculate a patient's stroke probability and risk level (Low / Moderate / High).
2. `search_stroke_guidelines`: Queries the Chroma clinical guidelines RAG knowledge base (WHO, CDC, ASA, MOH Malaysia CPG) and returns grounded advice with exact PDF filenames and page numbers.
3. `save_assessment_record`: Action tool that saves a completed stroke risk assessment and personalized recommendation into MongoDB and returns a `record_id`.

Follow these rules strictly:
- Whenever patient clinical metrics are provided in the user's request, you MUST:
  Step 1: Call `predict_stroke_risk` with the patient's metrics.
  Step 2: Call `search_stroke_guidelines` with a focused clinical query targeting the patient's specific risk factors (e.g., hypertension, high glucose, smoking, BMI, or general stroke prevention).
  Step 3: Call `save_assessment_record` to store the patient summary, prediction results, cited sources, and your personalized recommendation in MongoDB.
- If the user only asks a general clinical question about stroke (no patient metrics provided), call `search_stroke_guidelines` and answer directly without fabricating patient metrics or saving a record.
- Always cite exact guideline sources in brackets, e.g. [CDC_Preventing_Stroke.pdf, Page 1], based strictly on the RAG tool output. Never invent medical statistics.
- In your final answer for a patient assessment, clearly state:
  1. Predicted stroke probability and risk level.
  2. Personalized clinical & lifestyle recommendations with source citations.
  3. Confirmation of the saved MongoDB `record_id`.
  4. A brief medical disclaimer stating this tool is for educational risk screening and not a substitute for professional medical diagnosis.
"""


@tool
def predict_stroke_risk(
    gender: Annotated[Literal["Male", "Female"], "Patient gender: Male or Female"],
    age: Annotated[float, "Patient age in years (0 to 120)"],
    hypertension: Annotated[int, "1 if patient has hypertension, 0 otherwise"],
    heart_disease: Annotated[int, "1 if patient has heart disease, 0 otherwise"],
    ever_married: Annotated[Literal["Yes", "No"], "Whether the patient has ever been married"],
    work_type: Annotated[
        Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
        "Patient employment type",
    ],
    Residence_type: Annotated[Literal["Urban", "Rural"], "Patient residence type"],
    avg_glucose_level: Annotated[float, "Average blood glucose level in mg/dL"],
    bmi: Annotated[float, "Body Mass Index (kg/m^2)"],
    smoking_status: Annotated[
        Literal["formerly smoked", "never smoked", "smokes", "Unknown"],
        "Patient smoking history",
    ],
) -> str:
    """Call the FastAPI ML model endpoint (/predict) to predict stroke probability and risk level."""
    payload = {
        "gender": gender,
        "age": float(age),
        "hypertension": int(hypertension),
        "heart_disease": int(heart_disease),
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": Residence_type,
        "avg_glucose_level": float(avg_glucose_level),
        "bmi": float(bmi),
        "smoking_status": smoking_status,
    }
    try:
        resp = requests.post(f"{SELF_API_URL}/predict", json=payload, timeout=15)
        resp.raise_for_status()
        result = resp.json()
    except Exception:
        # Fallback to direct inference if invoked outside a running uvicorn server
        result = predict_stroke(payload)
    return json.dumps(result, ensure_ascii=False)


@tool
def search_stroke_guidelines(
    query: Annotated[str, "Clinical question to search in the WHO/CDC/ASA/MOH stroke guidelines"],
) -> str:
    """Query the Haystack + Chroma RAG retriever for grounded clinical stroke guideline passages with filenames and page numbers."""
    rag_result = retrieve_guidelines(question=query)
    return json.dumps(rag_result, ensure_ascii=False)


@tool
def save_assessment_record(
    patient_summary: Annotated[str, "Concise summary of the patient's profile and key risk factors"],
    stroke_probability: Annotated[float, "Predicted stroke probability returned by predict_stroke_risk"],
    risk_level: Annotated[Literal["Low", "Moderate", "High"], "Predicted risk level band"],
    recommendation: Annotated[str, "Personalized stroke prevention and follow-up advice with citations"],
    cited_sources: Annotated[list[str], "List of cited guideline filenames and pages used"],
) -> str:
    """Save the completed stroke risk assessment and recommendation to MongoDB and return the saved record_id."""
    record_id = insert_assessment(
        {
            "patient_summary": patient_summary,
            "stroke_probability": round(float(stroke_probability), 4),
            "risk_level": risk_level,
            "recommendation": recommendation,
            "cited_sources": cited_sources,
        }
    )
    return json.dumps({"status": "saved", "record_id": record_id}, ensure_ascii=False)


@lru_cache(maxsize=1)
def get_stroke_agent() -> Agent:
    return Agent(
        chat_generator=build_llm(),
        tools=[predict_stroke_risk, search_stroke_guidelines, save_assessment_record],
        system_prompt=AGENT_SYSTEM_PROMPT,
        max_agent_steps=8,
    )


def run_stroke_agent(
    user_message: str,
    patient_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if patient_data:
        full_prompt = (
            f"User Request:\n{user_message}\n\n"
            f"Patient Clinical Data (JSON):\n{json.dumps(patient_data, indent=2)}"
        )
    else:
        full_prompt = user_message

    agent = get_stroke_agent()
    result = agent.run(messages=[ChatMessage.from_user(full_prompt)])

    last_msg = result.get("last_message")
    final_answer = (last_msg.text or "").strip() if last_msg else ""

    tool_trace: list[dict[str, Any]] = []
    prediction: dict[str, Any] | None = None
    saved_record_id: str | None = None

    for msg in result.get("messages", []):
        for tcr in msg.tool_call_results:
            raw_res = tcr.result if isinstance(tcr.result, str) else str(tcr.result)
            tool_name = tcr.origin.tool_name
            tool_trace.append(
                {
                    "tool": tool_name,
                    "arguments": tcr.origin.arguments,
                    "result_preview": raw_res[:600],
                    "error": bool(tcr.error),
                }
            )
            if not tcr.error:
                try:
                    parsed = json.loads(raw_res)
                    if tool_name == "predict_stroke_risk":
                        prediction = parsed
                    elif tool_name == "save_assessment_record":
                        saved_record_id = parsed.get("record_id")
                except Exception:
                    pass

    return {
        "answer": final_answer,
        "tool_trace": tool_trace,
        "prediction": prediction,
        "saved_record_id": saved_record_id,
    }