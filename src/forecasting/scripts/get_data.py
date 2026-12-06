from forecasting.configuration import get_logger, get_dl_paths
from forecasting.etl.extract import get_kaggle_data

from pydantic import ValidationError

log = get_logger(name="data_extraction")

def main():
    log.info("Reading datalake's configuration.")
    try:
        dl_paths = get_dl_paths()
        log.info(f"Datalake is set to {dl_paths.raw} and {dl_paths.processed}.")
    except ValidationError as e:
        log.error(f'Unable to load datalake configuration. Error: {e}')
        raise

    log.info("Collecting data.")
    try:
        get_kaggle_data(output_dir=dl_paths.raw, log=log)
        log.info("Data collected")
    except Exception as e:
        log.error(f"Unable to collect data. Message: {e}")
        raise

if __name__ == "__main__":
    main()