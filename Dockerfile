FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY data/real ./data/real
COPY models ./models
COPY scripts ./scripts
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu ".[api]"

RUN useradd -m app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "marlfin.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
