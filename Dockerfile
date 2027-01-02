FROM python:3.12-slim

WORKDIR /app

# CPU-only PyTorch keeps the image much smaller
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# download the model at build time so the container starts faster
RUN python -c "from transformers import pipeline; pipeline('text-classification', model='QP8855445/steam-distilbert')"

COPY api.py .

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]