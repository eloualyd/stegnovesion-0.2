FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    STEGO_CHECKPOINT=outputs/image_cnn_baseline/best_model.pt \
    STEGO_DEVICE=cpu

WORKDIR /app

COPY requirements-serve.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --retries 15 --timeout 120 -r requirements-serve.txt

COPY . .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen(\"http://localhost:8000/health\")" || exit 1

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
