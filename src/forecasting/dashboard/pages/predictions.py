import streamlit as st
import pandas as pd

from forecasting.dashboard.utils import load_forecast, list_models, HORIZON


def page_predictions():
    st.title("🔮 Predicciones")
    c1, c2 = st.columns([2, 1])
    name = c1.selectbox("Modelo", list_models(), key="p_model")
    n = c2.number_input("Días a predecir (n)", min_value=1, max_value=HORIZON, value=7, step=1)

    fc = load_forecast(name)
    first = fc["date"].min()
    out = fc[fc["date"] < first + pd.Timedelta(days=int(n))].sort_values(["date", "store_nbr", "family"])

    f1, f2 = st.columns(2)
    stores = f1.multiselect("Filtrar tiendas", sorted(out["store_nbr"].unique().tolist()))
    fams = f2.multiselect("Filtrar familias", sorted(out["family"].unique().tolist()))
    if stores:
        out = out[out["store_nbr"].isin(stores)]
    if fams:
        out = out[out["family"].isin(fams)]

    st.caption(f"{len(out):,} filas · {int(n)} día(s) desde {first:%Y-%m-%d}")
    st.dataframe(out, use_container_width=True, hide_index=True)
    st.download_button("Descargar CSV", out.to_csv(index=False).encode("utf-8"),
                       file_name=f"predicciones_{name}.csv", mime="text/csv")