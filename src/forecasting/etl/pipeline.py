from pathlib import Path

from forecasting.configuration import get_dl_paths, get_logger
from forecasting.etl.extract import get_kaggle_data
from forecasting.etl.load import load
from forecasting.etl.transform import transform


def main():
    log = get_logger("etl_pipeline")

    dl_paths = get_dl_paths()
    raw_dir = Path(dl_paths.raw)
    processed_dir = Path(dl_paths.processed)

    get_kaggle_data(
        competition = 'store-sales-time-series-forecasting',
        output_dir=raw_dir
    )

    transform(
        raw_dir=raw_dir,
        processed_dir=processed_dir
    )

    load(
        processed_dir=processed_dir,
        log=log
    )


if __name__ == "__main__":
    main()