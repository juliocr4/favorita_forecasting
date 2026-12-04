FROM python:3.14-slim
ARG POETRY_GROUP
WORKDIR /app

RUN pip install --no-cache-dir poetry

COPY pyproject.toml poetry.lock ./

RUN poetry config virtualenvs.create false \
    && poetry install \
        --no-root \
        --with ${POETRY_GROUP} \
        --no-interaction \
        --no-ansi

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY src/ ./src/
RUN apt-get update && apt-get install -y --no-install-recommends libpq5

EXPOSE 8000
ENV PYTHONPATH=/app/src
CMD ["uvicorn", "forecasting.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
