# Image for the API and the Streamlit app (the command decides which one runs, see docker-compose.yml)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Install the dependencies first so that this layer is cached when only the code changes
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

COPY src ./src
COPY app ./app
COPY data/processed ./data/processed

# Train the models at build time so that the container starts in a few seconds
RUN python -m src.models.train

# Run as a normal user, not as root
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
