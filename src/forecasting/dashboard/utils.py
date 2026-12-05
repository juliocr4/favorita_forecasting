import streamlit as st
import requests
import pandas as pd
from typing import List
from datetime import date

from forecasting.configuration import get_gl_config
from forecasting.utils.builder import build_dataframe


API_URL = get_gl_config().api_url
HORIZON = 7

@st.cache_data(ttl=60)
def request(ruta: str, **params):
    r = requests.get(f"{API_URL}{ruta}", params=params, timeout=10)
    r.raise_for_status()
    return r.json()

@st.cache_data(ttl=60)
def request_post(ruta: str, **params):
    r = requests.post(f"{API_URL}{ruta}", params=params, timeout=10)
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
def load_data(dates: List[date] | pd.Series) -> pd.DataFrame | None:
    dates = dates if isinstance(dates, pd.Series) else pd.Series(dates)
    date_from, date_to = dates.min(), dates.max()
    df = pd.DataFrame(request(ruta='/data', schema='data', table='train', from_=0, from_date = date_from, to_date = date_to))
    return df

@st.cache_data(show_spinner="Cargando backtesting...")
def get_forecasted_data(model: str = "Naive") -> pd.DataFrame | None:
    df = pd.DataFrame(request(ruta='/forecast', model = model ))
    return df

@st.cache_data(show_spinner="Cargando backtesting...")
def forecast_data(n: int = 7, model: str = "Naive") -> pd.DataFrame | None:
    df = pd.DataFrame(request_post(ruta=f'/predict/{model}', n=n))
    df["date"] = pd.to_datetime(df["date"])
    return df