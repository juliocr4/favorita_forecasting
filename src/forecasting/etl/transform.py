import pandas as pd
from pathlib import Path


def transform(raw_dir: str | Path, processed_dir: str | Path):
    raw_dir = Path(raw_dir) if isinstance(raw_dir, str) else raw_dir
    processed_dir = Path(processed_dir) if isinstance(processed_dir, str) else processed_dir

    holidays = pd.read_csv(raw_dir/'holidays_events.csv', parse_dates = ['date'])
    holidays = holidays[holidays.transferred == False]
    holidays.to_csv(processed_dir/'holiday.csv', index=False)

    oil = pd.read_csv(raw_dir/'oil.csv', parse_dates = ['date'])
    oil_ts = pd.Series(data=oil.dcoilwtico.values, index=oil.date, name = 'dcoilwtico')
    oil_ts = oil_ts.interpolate('time').bfill()
    oil_ts.to_csv(processed_dir/'oil.csv', index=True)

    stores = pd.read_csv(raw_dir/'stores.csv')
    stores.to_csv(processed_dir/'store.csv', index=False)

    train = pd.read_csv(raw_dir/'train.csv', parse_dates = ['date'])
    train.to_csv(processed_dir/'train.csv', index=False)

    test = pd.read_csv(raw_dir/'test.csv', parse_dates = ['date'])
    test.to_csv(processed_dir/'test.csv', index=False)

    transact = pd.read_csv(raw_dir/'transactions.csv', parse_dates = ['date'])
    transact.to_csv(processed_dir/'transaction.csv', index=False)