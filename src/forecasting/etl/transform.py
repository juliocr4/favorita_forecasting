import pandas as pd
from pathlib import Path
from logging import Logger


# TODO: Volver esto un comando CLI.
def transform(
        raw_dir: str | Path,
        processed_dir: str | Path,
        log: Logger = Logger):

    raw_dir = Path(raw_dir) if isinstance(raw_dir, str) else raw_dir
    processed_dir = Path(processed_dir) if isinstance(processed_dir, str) else processed_dir

    log.info(f"Reading holidays_events.csv from {raw_dir}")
    try:
        holidays = pd.read_csv(raw_dir/'holidays_events.csv', parse_dates = ['date'])
        log.info("holidays_events.csv readed.")
    except FileNotFoundError:
        log.error("File path is incorrect or file does not exist.")
        raise
    except pd.errors.EmptyDataError:
        log.error("The file is completely empty or has no headers.")
        raise
    except pd.errors.ParserError as e:
        log.error(f"Error parsing CSV structure: {e}")
        raise
    except UnicodeDecodeError:
        log.error("Character encoding mismatch (try encoding='latin1').")
        raise

    log.info("Transforming holidays_events.csv")
    log.info(f"Saving holidays_events.csv into {processed_dir}/holiday.csv")
    try:
        holidays.to_csv(processed_dir/'holiday.csv', index=False)
        log.info(f"Saved holidays_events.csv in {processed_dir}/holiday.csv")
    except PermissionError:
        log.error(f"Error: Close '{processed_dir}' in other programs before saving.")
    except OSError as e:
        log.error(f"File system error (e.g., invalid path or disk full): {e}")
    except Exception as e:
        log.error(f"An unexpected error occurred: {e}")

    # TODO: Faltan error handlings
    oil = pd.read_csv(raw_dir/'oil.csv', parse_dates = ['date'])
    #oil_ts = pd.Series(data=oil.dcoilwtico.values, index=oil.date, name = 'dcoilwtico')
    #oil_ts = oil_ts.interpolate('time').bfill()
    oil.to_csv(processed_dir/'oil.csv', index=True)

    stores = pd.read_csv(raw_dir/'stores.csv')
    stores.to_csv(processed_dir/'store.csv', index=False)

    train = pd.read_csv(raw_dir/'train.csv', parse_dates = ['date'])
    train.to_csv(processed_dir/'train.csv', index=False)

    test = pd.read_csv(raw_dir/'test.csv', parse_dates = ['date'])
    test.to_csv(processed_dir/'test.csv', index=False)

    transact = pd.read_csv(raw_dir/'transactions.csv', parse_dates = ['date'])
    transact.to_csv(processed_dir/'transaction.csv', index=False)