# stroke-risk-advisor-ai

Full-stack AI stroke risk assessment assistant combining a predictive machine learning model, a Haystack + Chroma Retrieval-Augmented Generation (RAG) pipeline over public clinical stroke guidelines, an autonomous Haystack AI Agent, MongoDB persistence, and a Streamlit web interface (SWE402 Data Mining).

## Key Features & Architecture

- **Data Mining & Predictive Model (`notebooks/stroke_eda_and_modeling.ipynb`, `backend/app/predictor.py`)**: Exploratory data analysis, data cleaning, K-Means patient risk segmentation, multi-model comparison and `GridSearchCV` hyperparameter tuning. Exports a tuned `LogisticRegression` pipeline (`ROC-AUC = 0.837`, `Recall = 0.740`, `F1 = 0.316`) served via FastAPI.
- **Clinical RAG Pipeline (`backend/app/rag.py`)**: Haystack 3 indexing and query pipelines using `pypdf`, `DocumentCleaner`, `DocumentSplitter` (200 words, 40 overlap), local `sentence-transformers/all-MiniLM-L6-v2` embeddings, persistent `ChromaDocumentStore` (cosine distance), and Gemini via `FallbackChatGenerator` with strict `[filename, Page N]` citations.
- **Agentic Workflow (`backend/app/agent.py`)**: Haystack 3 `Agent` orchestrating three tools:
  1. `predict_stroke_risk` — calls the FastAPI `/predict` endpoint to compute stroke probability and risk band (`Low` / `Moderate` / `High`).
  2. `search_stroke_guidelines` — queries the Chroma clinical guideline vector store for grounded prevention advice.
  3. `save_assessment_record` — saves the completed assessment, prediction, and recommendations into MongoDB and returns the `record_id`.
- **Full-Stack & Containerized Deployment**: FastAPI backend (`:8000`), Streamlit frontend (`:8501`), and MongoDB 7 (`:27017`) orchestrated via Docker Compose.

## Project Structure

```text
stroke-risk-advisor-ai/
├── data/
│   └── healthcare-dataset-stroke-data.csv
├── docs/                                        # Public clinical stroke guideline PDFs
├── notebooks/
│   └── stroke_eda_and_modeling.ipynb            # Task 2a (EDA/Clustering) & Task 2b (Modeling)
├── backend/
│   ├── app/
│   │   ├── config.py                            # Environment variables, paths, and model constants
│   │   ├── predictor.py                         # Feature engineering and ML inference
│   │   ├── rag.py                               # Haystack 3 + Chroma indexing & RAG query pipelines
│   │   ├── database.py                          # MongoDB persistence (assessments & interaction logs)
│   │   ├── agent.py                             # Haystack 3 Agent with prediction, RAG, and DB tools
│   │   └── main.py                              # FastAPI application and documented endpoints
│   ├── models/
│   │   ├── stroke_model.joblib                  # Saved scikit-learn inference pipeline
│   │   └── model_metadata.json                  # Feature schema, threshold, and test metrics
│   ├── scripts/
│   │   ├── index_docs.py                        # Offline PDF ingestion into Chroma
│   │   ├── eval_rag.py                          # 6-question RAG evaluation script
│   │   └── rag_eval_results.json                # Recorded RAG evaluation outputs
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── app.py                                   # Streamlit UI (Agent, RAG Q&A, MongoDB History)
│   ├── requirements.txt
│   └── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

## Data Sources

### Structured Dataset
- [Kaggle: Stroke Prediction Dataset (fedesoriano)](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) — `data/healthcare-dataset-stroke-data.csv` (5,110 patient records, 12 attributes).

### RAG Document Collection (`docs/`)
- [ASA_Preventing_Stroke_Discussion_Guide](https://www.stroke.org/en/-/media/Stroke-Files/Stroke-Resource-Center/Prevention/Preventing-Stroke-Discussion-Guide.pdf?sc_lang=en)
- [CDC_Preventing_Stroke](https://www.cdc.gov/stroke/prevention/index.html)
- [CDC_Vital_Signs_Stroke_2017.pdf](https://www.cdc.gov/vitalsigns/pdf/2017-09-vitalsigns.pdf)
- [MOH_Malaysia_CPG_Ischaemic_Stroke_2020](https://www.neuro.org.my/assets/guideline/CPG%20Management%20of%20Ischaemic%20Stroke%203rd%20Edition%202020_Version%2003.04.2023%20%28softcopy%29.pdf)
- [WHO_Stroke_Fact_Sheet](https://www.who.int/news-room/fact-sheets/detail/stroke)

## Environment Configuration

API keys and credentials are loaded from environment variables and are never committed to source control.

1. Copy `.env.example` to `.env` in the repository root:
   ```bash
   cp .env.example .env
   ```
2. Set your Google AI Studio Gemini API key in `.env`:
   ```env
   GOOGLE_API_KEY=your-google-api-key-here
   MONGO_URI=mongodb://localhost:27017
   BACKEND_URL=http://localhost:8000
   ```

## Quick Start with Docker Compose (Recommended)

### Docker Hub Public Images
- **Backend**: `cheesion/stroke-advisor-backend:latest` ([Docker Hub](https://hub.docker.com/r/cheesion/stroke-advisor-backend))
- **Frontend**: `cheesion/stroke-advisor-frontend:latest` ([Docker Hub](https://hub.docker.com/r/cheesion/stroke-advisor-frontend))

### Run Using Published Images
Ensure Docker Desktop is running and `.env` contains a valid `GOOGLE_API_KEY`, then run:

```bash
docker compose pull
docker compose up -d
```

### Or Build and Run Locally
```bash
docker compose up --build -d
```

### Access the Application
- **Streamlit Frontend**: http://localhost:8501
- **FastAPI Swagger Docs**: http://localhost:8000/docs
- **Backend Health Check**: http://localhost:8000/health

To stop all containers:
```bash
docker compose down
```

## Local Development (Without Docker)

1. Create and activate a Python virtual environment (`Python 3.10–3.13`), then install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r backend/requirements.txt
   pip install -r frontend/requirements.txt
   ```
2. Index the clinical PDFs into Chroma (and optionally run the 6-question RAG evaluation):
   ```powershell
   python backend/scripts/index_docs.py
   python backend/scripts/eval_rag.py
   ```
3. Start MongoDB locally (e.g., via Docker):
   ```powershell
   docker run -d --name stroke-mongo -p 27017:27017 mongo:7
   ```
4. Start the FastAPI backend (from `backend/`):
   ```powershell
   cd backend
   uvicorn app.main:app --reload
   ```
5. Start the Streamlit frontend (in a second terminal from the repository root):
   ```powershell
   streamlit run frontend/app.py
   ```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns ML model status, indexed Chroma chunk count, and MongoDB connection status |
| `POST` | `/predict` | Runs stroke risk prediction using the saved `LogisticRegression` pipeline |
| `POST` | `/rag/query` | Retrieves relevant clinical guideline chunks from Chroma and generates a cited answer |
| `POST` | `/agent/chat` | Runs the Haystack AI Agent (prediction + RAG retrieval + MongoDB record saving) |
| `GET` | `/records` | Lists saved assessment records from MongoDB |

### Sample `POST /predict` Request
```json
{
  "gender": "Male",
  "age": 72.0,
  "hypertension": 1,
  "heart_disease": 1,
  "ever_married": "Yes",
  "work_type": "Private",
  "Residence_type": "Urban",
  "avg_glucose_level": 215.5,
  "bmi": 32.4,
  "smoking_status": "formerly smoked"
}
```

## Disclaimer

This application is developed for educational and decision-support screening purposes only and is not a substitute for professional medical diagnosis or clinical care.
