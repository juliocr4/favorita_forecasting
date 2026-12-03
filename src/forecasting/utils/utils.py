import pandas as pd
from darts import TimeSeries
from typing import Sequence
from sqlalchemy import inspect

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