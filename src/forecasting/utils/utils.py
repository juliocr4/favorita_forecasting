import pandas as pd
from darts import TimeSeries
from typing import Sequence
from sqlalchemy import inspect
import numpy as np

from forecasting.db.models import *
from forecasting.db.models.forecast import Forecast


MODELS = {
    'data': {
        "stores": Store,
        "holidays": Holiday,
        "oil": Oil,
        "test": Test,
        "train": Train,
        "transactions": Transaction
    },
    'forecasts': {
        'fsales': Forecast
    }
}

def ts_to_df_with_static(ts: TimeSeries):
  # Export time index and values, resetting index so 'date' is a column
  df = ts.to_dataframe().reset_index()

  # Attach static covariates if they exist
  if ts.static_covariates is not None:
    for col in ts.static_covariates.columns:
      df[col] = ts.static_covariates[col].iloc[0]

  return df

def get_model(schema_name: str, table_name: str):
    try:
        return MODELS.get(f"{schema_name}").get(f"{table_name}")
    except KeyError:
        raise ValueError(f"Tabla no permitida: {table_name}")

def models_to_df(models: Sequence[Train] | Sequence[Holiday] | Sequence[Store] | Sequence[Oil]) -> pd.DataFrame:
    if not models:
        return pd.DataFrame()

        # Get column names from the first model's mapper
    columns = [col.key for col in inspect(models[0]).mapper.column_attrs]

    # Extract values for each model
    data = [{col: getattr(model, col) for col in columns} for model in models]

    return pd.DataFrame(data)

def backtest_to_frame(X, bt) -> pd.DataFrame:
    """X: series originales. bt[i][w]: ventana w de la serie i (escala original).
    Devuelve: date, store_nbr, family, window, y_true, y_pred."""
    cols = {k: [] for k in ('date', 'store_nbr', 'family', 'window', 'y_true', 'y_pred')}
    for ts, windows in zip(X, bt):
        sc = ts.static_covariates.iloc[0]          # etiquetas desde la serie ORIGINAL
        store, family = int(sc['store_nbr']), str(sc['family'])
        for w, pred in enumerate(windows):
            actual = ts.slice_intersect(pred)      # mismas fechas que el pronóstico
            n = len(pred)
            cols['date'].append(pred.time_index.values)
            cols['store_nbr'].append(np.full(n, store, dtype='int16'))
            cols['family'].append(np.full(n, family, dtype=object))
            cols['window'].append(np.full(n, w, dtype='int16'))
            cols['y_true'].append(actual.univariate_values())
            cols['y_pred'].append(pred.univariate_values())
    return pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})