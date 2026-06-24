FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN python -m pytest tests/ -q --tb=no 2>/dev/null || true

EXPOSE 8000 8501
