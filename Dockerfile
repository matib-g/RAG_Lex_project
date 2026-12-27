# API image (LLM, embeddings, search). The UI image is built from the last stage.
FROM python:3.12-slim AS builder
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
# The container runs on CPU, so the CPU build of PyTorch saves several GB.
RUN pip install --no-cache-dir --prefix=/install torch --index-url https://download.pytorch.org/whl/cpu \
    && PYTHONPATH=/install/lib/python3.12/site-packages \
       CMAKE_ARGS="-DGGML_NATIVE=OFF" \
       pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.12-slim AS api
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home app
COPY --from=builder /install /usr/local
WORKDIR /app
COPY src/ src/
COPY eval/ eval/
COPY main.py .
RUN mkdir -p data models index /home/app/.cache/huggingface && chown -R app:app /app /home/app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/api/v1/health', timeout=4)"
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.12-slim AS ui
COPY requirements.txt /tmp/requirements.txt
RUN grep -E '^(streamlit|requests)==' /tmp/requirements.txt > /tmp/ui.txt \
    && pip install --no-cache-dir -r /tmp/ui.txt && useradd --create-home app
WORKDIR /app
COPY src/ui/ src/ui/
COPY .streamlit/ .streamlit/
USER app
EXPOSE 8501
CMD ["streamlit", "run", "src/ui/app.py", "--server.address", "0.0.0.0", "--server.port", "8501"]
