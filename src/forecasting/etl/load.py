import importlib
import logging
from pathlib import Path
import os
from pydantic import TypeAdapter, ValidationError
import pandas as pd
from tqdm import tqdm
from sqlalchemy import insert
from typing import List

from forecasting.connection import DatabaseConnection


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
            model_class = getattr(models, model)
        except AttributeError:
            log.error(f'Cannot import "{model}" from "{models_modules}"')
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

def main():
    processed_dir = Path(os.getenv("DATALAKE_DIR", "./datalake/processed"))
    load(processed_dir = processed_dir)


if __name__ == "__main__":
    main()