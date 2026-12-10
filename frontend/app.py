import os
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Stroke Risk Advisor AI",
    page_icon="🩺",
    layout="wide",
)

st.title("🩺 Stroke Risk Advisor AI")
st.caption(
    "Full-stack AI application combining ML risk prediction, Haystack + Chroma RAG over "
    "WHO/CDC/ASA/MOH stroke guidelines, an autonomous AI Agent, and MongoDB storage."
)

# Sidebar: Live backend health check
with st.sidebar:
    st.header("System Status")
    if st.button("Refresh Status", use_container_width=True):
        st.rerun()
    try:
        health = requests.get(f"{BACKEND_URL}/health", timeout=5).json()
        st.success("FastAPI Backend: Online")
        st.write(f"**Model:** `{health.get('model_loaded')}`")
        st.write(f"**RAG Chunks (Chroma):** `{health.get('rag_chunks_indexed')}`")
        mongo_ok = health.get("mongodb_connected", False)
        if mongo_ok:
            st.success(f"MongoDB: Connected ({health.get('saved_assessments', 0)} records)")
        else:
            st.warning("MongoDB: Disconnected")
    except Exception as exc:
        st.error(f"Backend unreachable: {exc}")

    st.divider()
    st.caption(f"Backend URL: `{BACKEND_URL}`")

tab_agent, tab_rag, tab_history = st.tabs(
    ["AI Risk Advisor (Agent)", "Guideline Q&A (RAG)", "Saved Records (MongoDB)"]
)


with tab_agent:
    st.subheader("Patient Stroke Risk Assessment & Personalized Plan")
    with st.form("agent_assessment_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            age = st.number_input("Age (years)", min_value=1.0, max_value=120.0, value=68.0, step=1.0)
            ever_married = st.selectbox("Ever Married", ["Yes", "No"])
            work_type = st.selectbox(
                "Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
            )
        with col2:
            hypertension = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)", index=1)
            heart_disease = st.selectbox("Heart Disease", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)", index=1)
            residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])
        with col3:
            avg_glucose_level = st.number_input(
                "Average Glucose Level (mg/dL)", min_value=40.0, max_value=400.0, value=215.5, step=0.5
            )
            bmi = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=80.0, value=32.4, step=0.1)
            smoking_status = st.selectbox(
                "Smoking Status", ["formerly smoked", "never smoked", "smokes", "Unknown"]
            )

        user_message = st.text_area(
            "Additional question or instruction for the AI Agent",
            value="Please predict my stroke risk, retrieve evidence-based prevention recommendations tailored to my risk factors, and save this assessment record.",
            height=80,
        )
        submitted = st.form_submit_button("Run AI Agent Assessment", type="primary", use_container_width=True)

    if submitted:
        payload = {
            "message": user_message,
            "patient_data": {
                "gender": gender,
                "age": age,
                "hypertension": hypertension,
                "heart_disease": heart_disease,
                "ever_married": ever_married,
                "work_type": work_type,
                "Residence_type": residence_type,
                "avg_glucose_level": avg_glucose_level,
                "bmi": bmi,
                "smoking_status": smoking_status,
            },
        }
        with st.spinner("Agent is running prediction, retrieving guidelines, and saving to MongoDB..."):
            try:
                resp = requests.post(f"{BACKEND_URL}/agent/chat", json=payload, timeout=240)
                if resp.status_code != 200:
                    st.error(f"Error {resp.status_code}: {resp.text}")
                else:
                    data = resp.json()
                    pred = data.get("prediction")
                    if pred:
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Stroke Probability", f"{pred['stroke_probability'] * 100:.2f}%")
                        m2.metric("Risk Level", pred["risk_level"])
                        m3.metric("Saved Record ID", data.get("saved_record_id") or "Not saved")

                    st.markdown("### Agent Assessment & Recommendations")
                    st.markdown(data["answer"])

                    with st.expander("Agent Reasoning & Tool Execution Trace", expanded=True):
                        for idx, step in enumerate(data.get("tool_trace", []), start=1):
                            status_icon = "❌" if step["error"] else "✅"
                            st.markdown(f"**Step {idx}: `{step['tool']}`** {status_icon}")
                            st.json(step["arguments"])
                            st.caption(f"Output preview: {step['result_preview']}")
            except Exception as exc:
                st.error(f"Request failed: {exc}")

with tab_rag:
    st.subheader("Ask Clinical Stroke Guidelines Directly (RAG)")
    rag_q = st.text_input(
        "Enter a clinical question",
        placeholder="e.g., What are the main warning signs of a stroke and how does blood pressure affect risk?",
    )
    top_k = st.slider("Retrieved passages (top_k)", min_value=2, max_value=8, value=4)
    if st.button("Search Guidelines", type="primary"):
        if len(rag_q.strip()) < 3:
            st.warning("Please enter a valid question.")
        else:
            with st.spinner("Retrieving relevant guideline passages and generating cited answer..."):
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/rag/query",
                        json={"question": rag_q.strip(), "top_k": top_k},
                        timeout=90,
                    )
                    if resp.status_code != 200:
                        st.error(f"Error {resp.status_code}: {resp.text}")
                    else:
                        data = resp.json()
                        st.markdown("### Answer")
                        st.markdown(data["answer"])
                        st.markdown("### Retrieved Sources")
                        for s in data.get("sources", []):
                            st.info(
                                f"**{s['source']} — Page {s['page']}** "
                                f"(cosine distance: `{s['cosine_distance']}`)\n\n{s['excerpt']}..."
                            )
                except Exception as exc:
                    st.error(f"Request failed: {exc}")

with tab_history:
    st.subheader("Saved Assessment Records in MongoDB")
    if st.button("Reload Records"):
        st.rerun()
    try:
        resp = requests.get(f"{BACKEND_URL}/records", params={"limit": 20}, timeout=10)
        if resp.status_code != 200:
            st.warning(f"Unable to fetch records ({resp.status_code}): {resp.text}")
        else:
            records = resp.json().get("records", [])
            if not records:
                st.info("No saved assessment records yet. Run an assessment in the first tab.")
            else:
                for rec in records:
                    header = (
                        f"[{rec.get('risk_level', 'N/A')} Risk | "
                        f"{rec.get('stroke_probability', 0) * 100:.1f}%] "
                        f"ID: {rec.get('id')} — {rec.get('created_at', '')[:19]} UTC"
                    )
                    with st.expander(header):
                        st.markdown(f"**Patient Summary:** {rec.get('patient_summary', '')}")
                        st.markdown(f"**Recommendations:**\n\n{rec.get('recommendation', '')}")
                        sources = rec.get("cited_sources", [])
                        if sources:
                            st.markdown("**Cited Sources:** " + ", ".join(sources))
    except Exception as exc:
        st.error(f"Could not connect to backend: {exc}")