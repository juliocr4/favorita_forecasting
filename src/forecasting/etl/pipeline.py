import sys
from pathlib import Path

from forecasting.configuration import get_dl_paths
from forecasting.etl import get_kaggle_data, transform, load


def main():
    dl_paths = get_dl_paths()
    raw_dir = Path(dl_paths.raw)
    processed_dir = Path(dl_paths.processed)

    path_extract = get_kaggle_data(
        competition = 'store-sales-time-series-forecasting',
        output_dir=raw_dir
    )

    transform(
        raw_dir=raw_dir,
        processed_dir=processed_dir
    )

    #load(
    #    processed_dir=processed_dir
    #)


if "__name__" == "__main__":
    sys.exit(main())