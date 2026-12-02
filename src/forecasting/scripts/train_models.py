from pathlib import Path
import pandas as pd
from darts.utils.model_selection import train_test_split

from forecasting.configuration import get_dl_paths, get_gl_config, get_logger
from forecasting.utils.builder import build_dataframe
from forecasting.models import *
from forecasting.utils.sampler import get_sample

log = get_logger(name="models_training")
ROOT = Path(__file__).resolve().parents[3]


def main():
    log.info("Starting models training")
    log.info("Reading processed path")
    dl_processed = Path(get_dl_paths().processed)
    log.info("Reading train csv")
    train = pd.read_csv(dl_processed/'train.csv', parse_dates=['date'], index_col=0)

    sample_size = get_gl_config().sample_size
    train = get_sample(train, sample_size=sample_size)

    log.info("Building dataframe")
    train_series = build_dataframe(target_df=train)
    log.info("Splitting time series")
    train_test_series, val_series = train_test_split(train_series, axis = 1, test_size=0.1)
    del train, train_series

    log.info("Defining and building NaiveModel")
    naive = NaiveModel()
    #naive.build()
    log.info("Training NaiveModel")
    naive.train(train_test_series)
    log.info("Evaluating NaiveModel")
    naive.evaluate(X_train=train_test_series, X_val=val_series)
    log.info(f"Saving Naive model in {get_gl_config().models_obj_path}")
    models_path = get_gl_config().models_obj_path
    naive.save(filepath=ROOT/models_path/f'{naive.model_name}.joblib')


if __name__ == "__main__":
    main()