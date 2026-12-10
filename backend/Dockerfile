# Build from repository root:
#   docker build -f backend/Dockerfile -t <dockerhub-user>/stroke-advisor-backend:latest .
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# Install CPU-only PyTorch first to avoid pulling multi-GB CUDA libraries
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy backend source, trained ML model, and public clinical guideline PDFs
COPY backend/ /app/backend/
COPY docs/ /app/docs/

# Pre-download the embedding model and pre-build the Chroma vector store at image build time
# (uses no API keys and avoids cold-start indexing on container startup)
RUN python /app/backend/scripts/index_docs.py

# Use the locally cached HuggingFace embedding model at runtime without network checks
ENV HF_HUB_OFFLINE=1

WORKDIR /app/backend

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
