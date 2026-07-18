FROM python:3.11-slim

WORKDIR /app

# System deps kept minimal; onnxruntime ships manylinux wheels.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
# Models are mounted at runtime (see compose.yml) so the image stays small and
# does not bake in a specific model version. Train with: python -m src.train_demo
COPY models ./models

ENV MODEL_ROOT=/app/models \
    REQUEST_LOG=/app/logs/requests.jsonl \
    API_HOST=0.0.0.0 \
    API_PORT=8000

EXPOSE 8000

CMD ["uvicorn", "src.serve_fastapi:app", "--host", "0.0.0.0", "--port", "8000"]
