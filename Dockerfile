FROM python:3.12-slim-bookworm

WORKDIR /app

COPY pyproject.toml README.md ./
COPY alembic.ini ./
COPY alembic ./alembic
COPY src ./src

# pdf: uploads; worker: RAG, SQS worker, Qdrant/LlamaIndex. psycopg2-binary: Alembic (sync) on startup.
RUN pip install --no-cache-dir -e ".[pdf,worker]" psycopg2-binary

ENV PYTHONPATH=/app/src
EXPOSE 8080

CMD ["python", "-m", "uvicorn", "credbl_ai_extract.backend.server:app", "--host", "0.0.0.0", "--port", "8080"]
