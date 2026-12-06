from forecasting.configuration import get_gl_config
import pandas as pd
import numpy as np
from darts import TimeSeries
from forecasting.models.utils import tuning_lightgbm
from darts.utils.model_selection import train_test_split
from pathlib import Path
from forecasting.connection import DatabaseConnection


def main():
    train = pd.read_csv('datalake/processed/train.csv', parse_dates=['date'], index_col=0)
    holidays = pd.read_csv('datalake/processed/holiday.csv', parse_dates=['date'])
    stores = pd.read_csv('datalake/processed/store.csv')

    sample_size = get_gl_config().sample_size
    #df = get_sample(train, sample_size=0.04)
    df = train

    n = len(df)
    df = df.merge(stores, left_on='store_nbr', right_on='store_nbr', how='left')
    df['store_nbr'] = df['store_nbr'].astype(str)
    assert n == len(df)

    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['weekday'] = df['date'].dt.weekday
    df['weekend'] = (df['weekday']>=5)
    df['dayofyear'] = df['date'].dt.dayofyear
    df['quarter'] = df['date'].dt.quarter
    df['daysinmonth'] = df['date'].dt.days_in_month

    ciclical_cols = [('month',12), ('day', df.daysinmonth), ('weekday',7), ('dayofyear',365), ('quarter',4)]

    for col_name, col_cycle in ciclical_cols:
            aux = df[col_name]/col_cycle
            df[f'{col_name}_x'] = np.cos(2*np.pi*aux)
            df[f'{col_name}_y'] = np.cos(2*np.pi*aux)

    df = df.drop([c[0] for c in ciclical_cols], axis = 1)

    local = (holidays[holidays.locale == 'Local'][['date', 'locale_name']]
                 .drop_duplicates()
                 .rename(columns={'locale_name': 'city'})
                 .assign(is_local=1))

    regional = (holidays[holidays.locale == 'Regional'][['date', 'locale_name']]
                .drop_duplicates()
                .rename(columns={'locale_name': 'state'})
                .assign(is_regional=1))

    national = (holidays[holidays.locale == 'National'][['date']]
                .drop_duplicates()
                .assign(is_national=1))

    df = (df.merge(local, on=['date', 'city'], how='left')
          .merge(regional, on=['date', 'state'], how='left')
          .merge(national, on='date', how='left'))

    assert n == len(df)

    flags = ['is_local', 'is_regional', 'is_national']
    df[flags] = df[flags].fillna(0).astype('int8')
    df['any'] = df[['is_local', 'is_regional', 'is_national']].any(axis=1)

    pos = pd.Series(range(len(df)), index=df.index)
    last_A = pos.where(df['any'] == True).ffill()
    df['days_since_holiday'] = pos - last_A

    last_B = pos.where(df['any'] == True).bfill()
    df['days_til_holiday'] = last_B-pos

    series_list = TimeSeries.from_group_dataframe(
                df,
                group_cols=['store_nbr', 'family'],
                time_col='date',
                value_cols='sales',
                freq='D',
                fill_missing_dates=True,
                fillna_value=0,
                static_cols=['city', 'state', 'type', 'cluster'],
            )

    future_covs_cols = ['onpromotion', 'year', 'weekend', 'daysinmonth', 'month_x',
           'month_y', 'day_x', 'day_y', 'weekday_x', 'weekday_y', 'dayofyear_x',
           'dayofyear_y', 'quarter_x', 'quarter_y', 'is_local', 'is_regional',
           'is_national', 'any', 'days_since_holiday', 'days_til_holiday']

    future_covs_ts = TimeSeries.from_group_dataframe(
        df,
        group_cols=['store_nbr', 'family'],
        time_col='date',
        value_cols=future_covs_cols,
        freq='D',
        fill_missing_dates=True,
        fillna_value=0,
    )

    train_test_series, val_series = train_test_split(series_list, axis = 1, test_size=0.1)
    cutoff = [ts.time_index.max() for ts in val_series]
    cutoff = np.max(cutoff)-pd.Timedelta(days=int(15))
    val_series, test_list = zip(*[ts.split_before(cutoff) for ts in val_series])

    with DatabaseConnection() as db:
        study = tuning_lightgbm.run_study(
            X_train=train_test_series,
            future_covs=future_covs_ts,
            storage=db.url,
            n_trials=10,
            horizon=7)

        best_model = tuning_lightgbm.refit_best(study=study,
                                                X_train=train,
                                                future_covs=future_covs_ts,
                                                X_val=val_series,
                                                horizon=7)
        best_model.save(filepath=Path('./models/'))


if __name__ == "__main__":
    main()
