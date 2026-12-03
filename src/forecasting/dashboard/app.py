"""Streamlit app: Favorita sales forecasting.

Ejecutar con:  streamlit run app.py
Requiere streamlit >= 1.36 (st.navigation / st.Page), plotly, pandas.

Las funciones de la seccion "ACCESO A DATOS Y MODELOS" son los unicos puntos
que debes adaptar a tu proyecto.
"""
import streamlit as st
from forecasting.dashboard.pages import *

st.set_page_config(page_title="Favorita Forecasting", page_icon="📈", layout="wide")


pages = [
    st.Page(page_intro, title="Introducción", icon="🏠", default=True),
    st.Page(page_data, title="Datos", icon="📊"),
    st.Page(page_models, title="Modelos", icon="🤖"),
    st.Page(page_predictions, title="Predicciones", icon="🔮"),
]
nav = st.navigation(pages)
nav.run()
