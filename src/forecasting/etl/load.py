import pandas as pd
from pydantic import TypeAdapter, ValidationError
from sqlalchemy import insert
from tqdm import tqdm
import importlib
from typing import List
import logging
from forecasting.connection import DatabaseConnection
from pathlib import Path


def load(
        processed_dir: str | Path,
        log : logging.Logger | None = None,
        chunk_size : int = 10000
        ):
    processed_dir = Path(processed_dir) if isinstance(processed_dir, str) else processed_dir

    schemas = importlib.import_module('forecasting.schemas')
    schemas_modules = schemas.__all__

    models = importlib.import_module('forecasting.db.models')
    models_modules = models.__all__

    for schema, model in zip(schemas_modules, models_modules):
        try:
            schema_class = getattr(schemas, schema)
            adapter = TypeAdapter(List[schema_class])
        except AttributeError:
            log.error(f'Cannot import "{schema}" from "forecasting.schemas"')
            exit()

        try:
            model_class = getattr(models_modules, model)
        except AttributeError:
            log.error(f'Cannot import "{model}" from "forecasting.db.models"')
            exit()

        csv_name = model.lower() + '.csv'
        df = pd.read_csv(processed_dir/csv_name)

        with DatabaseConnection() as db:
            db.connect()
            session = db.session()

            for start in tqdm(range(0, len(df), chunk_size), total = len(df)//chunk_size + 1):
                chunk = df.iloc[start:start + chunk_size]
                records = chunk.to_dict(orient="records")

                try:
                    validated = adapter.validate_python(records)
                except ValidationError as e:
                    raise ValueError(f"Validation failed in rows {start}-{start+len(chunk)}") from e

                rows = [item.model_dump() for item in validated]
                session.execute(insert(model_class), rows)

            session.commit()