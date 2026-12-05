"""API del ejemplo: predice las emisiones de CO₂ de un vehículo y registra cada predicción en la BD.

Endpoints:  GET /health · GET /modelo · POST /predict · GET /datos · GET /predicciones · GET /docs
Variables de entorno: DATABASE_URL, MODEL_PATH (por defecto /models/modelo.joblib)
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import darts
from fastapi import FastAPI, HTTPException, Query
from sqlalchemy import insert, inspect, select
from pydantic import TypeAdapter, ValidationError
from typing import List, Tuple, Annotated
import numpy as np
from datetime import datetime, timezone,date
from zoneinfo import ZoneInfo

from forecasting.configuration import get_logger, get_gl_config
from forecasting.schemas.forecast import ForecastCreate
from forecasting.utils.utils import ts_to_df_with_static
from forecasting.connection import DatabaseConnection
from forecasting.db.models.forecast import Forecast
from forecasting.utils.utils import get_model

log = get_logger("api")

models_obj_path = get_gl_config().models_obj_path
models_data: dict = {}


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    """Al arrancar: carga el modelo una sola vez y crea la tabla de predicciones si no existe."""
    for model_name in os.listdir(models_obj_path):
        model_dict: dict = {}

        model_path = Path(models_obj_path)/model_name
        model_obj = joblib.load(model_path.with_suffix(".joblib"))
        model_dict["modelo"] = model_obj
        model_dict["ficha"] = model_obj.info
        models_data.update({f"{model_obj.model_name}": model_dict})

        entrenado_con = model_obj.info.get("darts_version")
        if entrenado_con and entrenado_con != darts.__version__:
            log.warning(f"El modelo {model_obj.model_name} se entrenó con darts %s y la API usa %s: fija la misma versión.",
                    entrenado_con, darts.__version__)
        log.info("Modelo cargado desde %s", models_obj_path)
    yield
    models_data.clear()


app = FastAPI(title="API Favorita Forecasting", version="1.0.0", lifespan=ciclo_de_vida)


@app.get("/health")
def health():
    mask = True
    for model_name in os.listdir(models_obj_path):
        model_name = model_name.split('.')[0]
        mask &= model_name in models_data
    return {"estado": "ok", "modelo_cargado": mask}

@app.get("/list_models")
def list_models():
    models_ls = [ f for f in os.listdir(models_obj_path) if os.path.isfile(os.path.join(models_obj_path, f))]
    return [Path(model_obj).with_suffix("") for model_obj in models_ls]

@app.get("/info/{model_name}")
def modelo_info(model_name: str):
    model = models_data.get(model_name).get("modelo")
    return model.info


@app.post("/predict/{model_name}", response_model=List[ForecastCreate])
def predict(n: int, model_name: str):
    model = models_data.get(f"{model_name}").get("modelo")
    pred = model.predict(n = n)
    adapter = TypeAdapter(List[ForecastCreate])
    version = model.info.get("version", "desconocida")
    preds = []
    for ts in pred:
        df = ts_to_df_with_static(ts)
        df['forecast_date'] = datetime.now(ZoneInfo("America/Bogota"))
        df['model_version'] = version
        df['model'] = model_name
        records = df.to_dict(orient="records")
        with DatabaseConnection() as db:
            db.connect()
            session = db.session()
            try:
                validated = adapter.validate_python(records)
            except ValidationError as e:
                log.error(f"Validation failed")
                raise
            rows = [item.model_dump() for item in validated]
            preds += validated
            session.execute(insert(Forecast), rows)
            session.commit()
    return preds

@app.get("/schemas")
def list_schemas():
    with DatabaseConnection() as db:
        db.connect()
        ins = inspect(db._engine)
    schemas = ins.get_schema_names()
    return [schema for schema in schemas if schema not in ["public", "information_schema"]]

@app.get("/tables/{schema}")
def list_tables(schema: str):
    with DatabaseConnection() as db:
        db.connect()
        ins = inspect(db._engine)
    return ins.get_table_names(schema=schema)

@app.get("/data")
def query_table(schema: str = "data",
                table: str = "holidays",
                limit: int |  None = None,
                from_: int = 0,
                on_date: str | None = None,
                from_date: str | None = None,
                to_date: str | None = None
                ):
    """Lee una tabla cargada por el ETL (paginada)."""
    table_model = get_model(schema_name=schema, table_name=table)

    stmt = select(table_model).offset(from_).limit(limit)
    if on_date is not None:
        date_ = date.fromisoformat(on_date)
        stmt = stmt.where(table_model.date == date_)
    if from_date is not None and to_date is not None:
        date_from, date_to = date.fromisoformat(from_date), date.fromisoformat(to_date)
        stmt = stmt.where(table_model.date.between(date_from, date_to))

    with DatabaseConnection() as db:
        db.connect()
        session = db.session()
        result = session.execute(stmt)
    result = result.scalars().all()
    if table == 'oil':
        for _, res in enumerate(result):
            result[_].dcoilwtico = None if np.isnan(res.dcoilwtico) else res.dcoilwtico
    return result

@app.get("/forecast")
def query_forecasts(
                limit: int |  None = None,
                from_: int = 0,
                on_date: str | None = None,
                from_date: str | None = None,
                to_date: str | None = None,
                model: str | None = None,
                model_version: str | None = None
                ):
    """Lee una tabla cargada por el ETL (paginada)."""

    stmt = select(Forecast).offset(from_).limit(limit)
    if on_date is not None:
        date_ = date.fromisoformat(on_date)
        stmt = stmt.where(Forecast.date == date_)

    if from_date is not None and to_date is not None:
        date_from, date_to = date.fromisoformat(from_date), date.fromisoformat(to_date)
        stmt = stmt.where(Forecast.date.between(date_from, date_to))

    if model:
        stmt = stmt.where(Forecast.model == model)

    if model_version:
        stmt = stmt.where(Forecast.model_version == model_version)

    with DatabaseConnection() as db:
        db.connect()
        session = db.session()
        result = session.execute(stmt)
    result = result.scalars().all()
    return result