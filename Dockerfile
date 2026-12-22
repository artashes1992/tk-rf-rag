# The web app, the HTTP API and the MCP endpoint (/mcp) with hybrid search, on port 8000.
# The embedding model and the paragraph vectors are built into the image: it starts offline.
#
#   docker build -t tk-rf-rag . && docker run -p 8000:8000 tk-rf-rag
#   docker compose up --build        # the same, with the vectors in Qdrant
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf \
    TK_RAG_CACHE=/opt/tk-rag \
    TK_RAG_RETRIEVAL=hybrid

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[vector]"

# Download the pinned model and embed the 2815 paragraphs now rather than on the first request.
RUN python -m tk_rag.hybrid "Могут ли заставить работать ночью?" && chmod -R a+rX /opt/hf /opt/tk-rag

RUN useradd --create-home --uid 10001 app
USER app
ENV HF_HUB_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=8)"]
CMD ["uvicorn", "tk_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
