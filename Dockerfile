FROM python:3.12-slim-bookworm

WORKDIR /app

COPY pyproject.toml setup.cfg README.md ./
COPY src ./src

RUN pip install --no-cache-dir -e ".[pdf]"

ENV PYTHONPATH=/app/src
EXPOSE 8080

CMD ["uvicorn", "credible_ai_extract.backend.server:app", "--host", "0.0.0.0", "--port", "8080"]
