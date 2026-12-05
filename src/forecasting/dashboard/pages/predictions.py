import streamlit as st
import pandas as pd
from datetime import date

from forecasting.dashboard.utils import list_models, HORIZON, forecast_data, get_forecasted_data


def page_predictions():
    st.title("🔮 Predicciones")
    with st.form("my_form"):
        c1, c2 = st.columns([2, 1])
        name = c1.selectbox("Modelo", list_models(), key="p_model")
        n = c2.number_input("Días a predecir (n)", min_value=0, value = 0, max_value=HORIZON,step=1)
        submitted = st.form_submit_button("Predecir")
        fc = pd.DataFrame([])
        if submitted:
            if n > 0:
                fc = forecast_data(n = n, model=name)

            #first = fc["date"].min()
            #out = fc[fc["date"] < first + pd.Timedelta(days=int(n))].sort_values(["date", "store_nbr", "family"])

            #f1, f2 = st.columns(2)
            #stores = f1.multiselect("Filtrar tiendas", sorted(out["store_nbr"].unique().tolist()))
            #fams = f2.multiselect("Filtrar familias", sorted(out["family"].unique().tolist()))
            #if stores:
            #    out = out[out["store_nbr"].isin(stores)]
            #if fams:
            #    out = out[out["family"].isin(fams)]

            #st.caption(f"{len(out):,} filas · {int(n)} día(s) desde {first:%Y-%m-%d}")
    st.dataframe(fc, use_container_width=True, hide_index=True)
    st.download_button("Descargar CSV", fc.to_csv(index=False).encode("utf-8"),
                   file_name=f"predicciones_{name}.csv", mime="text/csv")