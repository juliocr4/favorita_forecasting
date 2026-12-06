import importlib
import logging
from pathlib import Path
from pydantic import TypeAdapter, ValidationError
import pandas as pd
from tqdm import tqdm
from sqlalchemy import insert
from typing import List
from logging import Logger

from forecasting.connection import DatabaseConnection
from forecasting.utils.sampler import get_sample
from forecasting.configuration import get_gl_config


def load(
        processed_dir: str | Path,
        log : logging.Logger | None = Logger,
        chunk_size : int = 10000,
        ):

    processed_dir = Path(processed_dir) if isinstance(processed_dir, str) else processed_dir

    log.info("Importing schemas")
    try:
        schemas = importlib.import_module('forecasting.schemas')
        log.info("Schemas imported")
    except ModuleNotFoundError as e:
        # Specifically handles when the target module (or a dependency inside it) doesn't exist
        log.error(f"Module 'forecasting.schemas' could not be found: {e}")
        raise
    except ImportError as e:
        # Catches other import-related issues (e.g., circular imports, missing attributes, C-extension errors)
        log.error(f"Import failed for 'forecasting.schemas': {e}")
        raise
    except Exception as e:
        # Catches runtime errors triggered while executing the module's top-level code (e.g., SyntaxError, ZeroDivisionError)
        log.error(f"Error executing 'forecasting.schemas' during import: {e}")
        raise
    schemas_modules = schemas.__all__

    log.info("Importing models")
    try:
        models = importlib.import_module('forecasting.db.models')
        log.info("Models imported")
    except ModuleNotFoundError as e:
        # Specifically handles when the target module (or a dependency inside it) doesn't exist
        log.error(f"Module 'forecasting.db.models' could not be found: {e}")
        raise
    except ImportError as e:
        # Catches other import-related issues (e.g., circular imports, missing attributes, C-extension errors)
        log.error(f"Import failed for 'forecasting.db.models': {e}")
        raise
    except Exception as e:
        # Catches runtime errors triggered while executing the module's top-level code (e.g., SyntaxError, ZeroDivisionError)
        log.error(f"Error executing 'forecasting.db.models' during import: {e}")
        raise
    models_modules = models.__all__

    assert len(models_modules) == len(schemas_modules), "Each model need to have its corresponding schema"

    for schema, model in tqdm(zip(schemas_modules, models_modules), total=len(models_modules)):
        log.info(f"Uploading data for model = {model}")
        try:
            log.info(f'Importing schema {schema}')
            schema_class = getattr(schemas, schema)
            adapter = TypeAdapter(List[schema_class])
            log.info(f"Schema {schema} imported")
        except AttributeError:
            log.error(f'Cannot import "{schema}" from "forecasting.schemas"')
            raise

        try:
            log.info(f'Importing model {model}')
            model_class = getattr(models, model)
            log.info(f'Model {model} imported')
        except AttributeError:
            log.error(f'Cannot import "{model}" from "{models_modules}"')
            raise

        csv_name = model.lower() + '.csv'

        # TODO: Buscar la forma de no tener que volver a escribir los manejos de errores
        #   que ya se han hecho antes.
        df = pd.read_csv(processed_dir/csv_name)
        if model == 'Train':
            sample_size = get_gl_config().sample_size
            df = get_sample(df, sample_size=sample_size)

        log.info('Instantiating DBConnection')
        with DatabaseConnection() as db:
            log.info('Connecting to DB')
            db.connect()
            log.info('Connected')
            session = db.session()

            log.info("Inserting data")
            for start in tqdm(range(0, len(df), chunk_size), total = len(df)//chunk_size + 1):
                chunk = df.iloc[start:start + chunk_size]
                records = chunk.to_dict(orient="records")

                try:
                    validated = adapter.validate_python(records)
                except ValidationError as e:
                    log.error(f"Validation failed in rows {start}-{start+len(chunk)}")
                    raise

                rows = [item.model_dump() for item in validated]
                session.execute(insert(model_class), rows)

            session.commit()