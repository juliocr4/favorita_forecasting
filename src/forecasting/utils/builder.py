import pandas as pd
from darts import TimeSeries
from pathlib import Path
from typing import Literal
from typing import List, Tuple

from forecasting.configuration import get_dl_paths


def build_dataframe(target_df: pd.DataFrame,
                    holiday: pd.DataFrame | None = None,
                    store: pd.DataFrame | None = None,
                    oil: pd.DataFrame | None = None,
                    transactions: pd.DataFrame | None = None,
                    return_type : Literal["ts", "df", "both"] = 'ts',
                    static_cols: List[str] | None = None,
                    ) -> pd.DataFrame | Tuple[pd.DataFrame, List[TimeSeries]]:

    dl_processed = Path(get_dl_paths().processed)

    holidays = holiday if holiday is not None else pd.read_csv(dl_processed/'holiday.csv', parse_dates=['date'])
    holidays = holidays[holidays.transferred == False]
    stores = store if store is not None else pd.read_csv(dl_processed/'store.csv')

    n = len(target_df)
    df = target_df.merge(stores, left_on='store_nbr', right_on='store_nbr', how='left')

    assert len(df) == n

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

    flags = ['is_local', 'is_regional', 'is_national']
    df[flags] = df[flags].fillna(0).astype('int8')

    assert len(df) == n

    if oil is not None:
        oil = pd.read_csv(dl_processed/'oil.csv', parse_dates=['date'])
        df = df.merge(oil, left_on='date', right_on='date', how='left')
        assert len(df) == n

    if transactions is not None:
        transactions = pd.read_csv(dl_processed/'transaction.csv', parse_dates=['date'])
        df = df.merge(transactions, right_on=['date', 'store_nbr'], left_on=['date', 'store_nbr'], how='left')
        assert len(df) == n

    df['store_nbr'] = df['store_nbr'].astype(str)

    if return_type in ["ts", "both"]:

        series_list = TimeSeries.from_group_dataframe(
            df,
            group_cols=['store_nbr', 'family'],
            time_col='date',
            value_cols='sales',
            freq='D',
            fill_missing_dates=True,
            fillna_value=0,
            static_cols=static_cols,
        )
        return series_list if return_type == "ts" else (df, series_list)

    if return_type == "df":
        return df
