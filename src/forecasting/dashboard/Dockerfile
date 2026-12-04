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
RUN pip install -e .

RUN useradd --create-home app
ENV PYTHONPATH=/app/src
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "src/forecasting/dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]