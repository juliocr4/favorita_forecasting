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

COPY src/ ./src/

RUN apt-get update && apt-get install -y --no-install-recommends libpq5

RUN poetry install --only-root --no-interaction --no-ansi

CMD ["load-data"]