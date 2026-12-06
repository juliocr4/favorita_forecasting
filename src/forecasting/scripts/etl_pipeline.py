from forecasting.configuration import get_logger, get_dl_paths, get_kaggle_auth
from forecasting.etl import load, transform
from forecasting.etl.extract import get_kaggle_data

from pydantic import ValidationError

log = get_logger(name="etl_pipeline")

def main():
    log.info("Reading datalake's configuration.")
    try:
        dl_paths = get_dl_paths()
        log.info(f"Datalake is set to {dl_paths.raw} and {dl_paths.processed}.")
    except ValidationError as e:
        log.error(f'Unable to load datalake configuration. Error: {e}')
        raise ValueError(f'Unable to load datalake configuration. Error: {e}')

    log.info("Collecting data.")
    try:
        get_kaggle_data(output_dir=dl_paths.raw, log=log)
        log.info("Data collected")
    except Exception as e:
        log.error(f"Unable to collect data. Message: {e}")
        raise

    log.info("Transforming data.")
    try:
        transform(raw_dir=dl_paths.raw, processed_dir=dl_paths.processed, log=log)
        log.info("Data transformed")
    except Exception as e:
        log.error(f"Unable to transform data. Message: {e}")

    log.info("Uploading data to DB.")
    try:
        load(processed_dir=dl_paths.processed, log=log)
        log.info("Data uploaded")
    except Exception as e:
        log.error(f"Unable to upload data. Message: {e}")

if __name__ == "__main__":
    main()