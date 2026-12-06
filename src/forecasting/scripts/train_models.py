from pathlib import Path
import pandas as pd
from darts.utils.model_selection import train_test_split
from darts import TimeSeries

from forecasting.configuration import get_dl_paths, get_gl_config, get_logger
from forecasting.utils.builder import build_dataframe
from forecasting.models import *
from forecasting.utils.sampler import get_sample
from forecasting.models.utils import tuning_lightgbm
from forecasting.connection import DatabaseConnection
import numpy as np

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
    df, train_series = build_dataframe(target_df=train, static_cols=['city', 'state', 'type', 'cluster'], return_type='both')
    log.info("Splitting time series")
    train_test_series, val_series = train_test_split(train_series, axis = 1, test_size=0.1)
    cutoff = [ts.time_index.max() for ts in val_series]
    cutoff = np.max(cutoff) - pd.Timedelta(days=int(15))
    val_series, _ = zip(*[ts.split_before(cutoff) for ts in val_series])
    del train, train_series

    models_path = get_gl_config().models_obj_path

    log.info("Training Naive Model")
    naive = Naive(horizon=16)
    log.info("Training NaiveModel")
    naive.train(train_test_series)
    log.info("Evaluating NaiveModel")
    naive.evaluate(x_train=train_test_series, x_val=val_series)
    log.info(f"Saving Naive model in {get_gl_config().models_obj_path}")
    naive.save(filepath=ROOT/models_path)

    log.info("Training LinearRegression Model")
    future_covs_cols = ['onpromotion', 'is_local', 'is_regional', 'is_national']
    future_covs_ts = TimeSeries.from_group_dataframe(
        df,
        group_cols=['store_nbr', 'family'],
        time_col='date',
        value_cols=future_covs_cols,
        freq='D',
        fill_missing_dates=True,
        fillna_value=0,
    )

    lr = LinearRegression()
    lr.train(x_train=train_test_series, future_covariates=future_covs_ts)
    lr.evaluate(x_train=train_test_series, x_val=val_series, future_covariates=future_covs_ts)
    lr.save(filepath=ROOT / models_path)

    log.info("Training LightGBM Model")
    lg = LightGBM(horizon=16, lags=28, max_samples_per_ts=365,
                    model_params={'n_estimators': 300, 'num_leaves': 63})
    lg.train(x_train=train_test_series, future_covariates=future_covs_ts)
    lg.evaluate(x_train=train_test_series, x_val=val_series, future_covariates=future_covs_ts)
    lg.save(filepath=ROOT / models_path)

    with DatabaseConnection() as db:
        study = tuning_lightgbm.run_study(
            X_train=train_test_series,
            future_covs=future_covs_ts,
            storage=db.url,
            n_trials=10,
            study_name='favorita_forecast_5',
            horizon=16)

        #study = load_study(study_name='lgbm_favorita', storage=db.url)
        best_model = tuning_lightgbm.refit_best(study=study,
                                                X_train=train_test_series,
                                                future_covs=future_covs_ts,
                                                X_val=val_series,
                                                horizon=16)
        best_model.save(filepath=ROOT / models_path)




if __name__ == "__main__":
    main()