from forecasting.configuration import get_logger, get_dl_paths
from forecasting.etl import load

from pydantic import ValidationError

log = get_logger(name="data_upload")

def main():
    log.info("Reading datalake's configuration.")
    try:
        dl_paths = get_dl_paths()
        log.info(f"Datalake is set to {dl_paths.raw} and {dl_paths.processed}.")
    except ValidationError as e:
        log.error(f'Unable to load datalake configuration. Error: {e}')
        raise ValueError(f'Unable to load datalake configuration. Error: {e}')

    log.info("Uploading data to DB.")
    try:
        load(processed_dir=dl_paths.processed, log=log)
        log.info("Data uploaded")
    except Exception as e:
        log.error(f"Unable to upload data. Message: {e}")

if __name__ == "__main__":
    main()