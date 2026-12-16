FROM python:3.14-slim AS base
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt requirements-integrations.txt ./
RUN pip install --no-cache-dir -r requirements-integrations.txt
COPY src/ src/
COPY data/ data/
COPY models/ models/

FROM base AS test
COPY requirements-dev.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY tests/ tests/
RUN pytest -p no:cacheprovider && python -m src.mlops.eval_agents

FROM base AS runtime
RUN useradd --create-home app
USER app
EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
