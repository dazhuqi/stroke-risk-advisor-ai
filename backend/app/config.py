import os
from pathlib import Path
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

# Load root .env if present (Docker passes env vars directly)
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

DOCS_DIR = Path(os.getenv("DOCS_DIR", PROJECT_ROOT / "docs"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", BACKEND_DIR / "chroma_db"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", BACKEND_DIR / "models" / "stroke_model.joblib"))
METADATA_PATH = Path(os.getenv("METADATA_PATH", BACKEND_DIR / "models" / "model_metadata.json"))

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_COLLECTION = "stroke_guidelines"
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "6"))

GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "stroke_advisor")
SELF_API_URL = os.getenv("SELF_API_URL", "http://127.0.0.1:8000")