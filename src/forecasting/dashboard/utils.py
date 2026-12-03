import streamlit as st
import requests
import pandas as pd
import numpy as np

from forecasting.configuration import get_gl_config
from forecasting.utils.builder import build_dataframe


API_URL = get_gl_config().api_url
HORIZON = 7

@st.cache_data(ttl=60)
def request(ruta: str, **params):
    r = requests.get(f"{API_URL}{ruta}", params=params, timeout=10)
    r.raise_for_status()
    return r.json()


@st.cache_data(show_spinner="Cargando datos...")
def load_df() -> pd.DataFrame:
    train = pd.DataFrame(request(ruta='/data', schema='data', table='train', from_=0))
    train["date"] = pd.to_datetime(train["date"])
    holiday = pd.DataFrame(request(ruta='/data', schema='data', table='holidays', from_=0))
    holiday["date"] = pd.to_datetime(holiday["date"])
    store = pd.DataFrame(request(ruta='/data', schema='data', table='stores', from_=0))

    df = build_dataframe(target_df=train, holiday=holiday, store=store, return_type="df")
    df["date"] = pd.to_datetime(df["date"])
    df["store_nbr"] = df["store_nbr"].astype(int)
    return df


@st.cache_data(show_spinner=False)
def load_oil() -> pd.DataFrame:
    oil = pd.DataFrame(request(ruta='/data', schema='data', table='oil', from_=0))
    oil["date"] = pd.to_datetime(oil["date"])
    return oil.rename(columns={"dcoilwtico": "oil_price"})


def list_models() -> list[str]:
    model_list = request(ruta="/list_models")
    return model_list


@st.cache_data(show_spinner=False)
def load_model_card(model_name: str) -> dict:
    model_info = request(f'/info/{model_name}')
    return model_info


@st.cache_data(show_spinner="Cargando backtesting...")
def load_backtest(name: str) -> pd.DataFrame:
    """Columnas: date, store_nbr, family, y_true, y_pred (escala original)."""
    #path = MODELS_DIR / name / "backtest.parquet"
    #if path.exists():
    #    out = pd.read_parquet(path)
    #    out["date"] = pd.to_datetime(out["date"])
    #    return out
    # Demo: naive estacional (k=7) sobre los ultimos HORIZON dias
    df = load_df()
    last = df["date"].max()
    val = df[df["date"] > last - pd.Timedelta(days=HORIZON)].copy()
    ref = df[df["date"] > last - pd.Timedelta(days=HORIZON + 7)].copy()
    ref["dow"] = ref["date"].dt.dayofweek
    base = (ref[ref["date"] <= last - pd.Timedelta(days=HORIZON)]
            .groupby(["store_nbr", "family", "dow"])["sales"].last().rename("y_pred").reset_index())
    val["dow"] = val["date"].dt.dayofweek
    val = val.merge(base, on=["store_nbr", "family", "dow"], how="left")
    return val.rename(columns={"sales": "y_true"})[
        ["date", "store_nbr", "family", "y_true", "y_pred"]].fillna(0)


@st.cache_data(show_spinner="Cargando predicciones...")
def load_forecast(name: str) -> pd.DataFrame:
    """Predicciones futuras. Columnas: date, store_nbr, family, y_pred."""
    #path = MODELS_DIR / name / "forecast.parquet"
    #if path.exists():
    #    out = pd.read_parquet(path)
    #    out["date"] = pd.to_datetime(out["date"])
    #    return out
    # Demo: repetir la ultima semana hacia adelante
    df = load_df()
    last = df["date"].max()
    week = df[df["date"] > last - pd.Timedelta(days=7)].copy()
    frames = []
    for d in range(1, HORIZON + 1):
        fut = last + pd.Timedelta(days=d)
        src = week[week["date"].dt.dayofweek == fut.dayofweek][["store_nbr", "family", "sales"]]
        frames.append(src.assign(date=fut).rename(columns={"sales": "y_pred"}))
    return pd.concat(frames, ignore_index=True)[["date", "store_nbr", "family", "y_pred"]]