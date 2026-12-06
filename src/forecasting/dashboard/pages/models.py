import streamlit as st
import plotly.graph_objects as go
import numpy as np
from forecasting.metrics import  PooledRmsle

from forecasting.dashboard.utils import list_models, load_model_card, load_data, get_forecasted_data

def page_models():
    st.title("🤖 Modelos")
    name = st.selectbox("Modelo", list_models())

    left, right = st.columns([1, 2])
    with left:
        info = load_model_card(name)
        st.subheader("Ficha del modelo")
        st.json(info, expanded=1)

    with right:
        st.subheader("Predicciones vs reales")
        predicts = get_forecasted_data(model=name)
        actuals = load_data(predicts.date)

        c1, c2 = st.columns(2)
        pairs = actuals[['store_nbr', 'family']].drop_duplicates()

        stores = sorted(actuals["store_nbr"].unique().tolist())
        store = c1.selectbox("Tienda", stores)

        families = actuals[actuals.store_nbr == store].family.unique().tolist()
        family = c2.selectbox("Familia", families, key="m_family")

        s = actuals[(actuals["store_nbr"] == store) & (actuals["family"] == family)].sort_values("date")
        t = predicts[(predicts["store_nbr"] == store) & (predicts["family"] == family)].sort_values("date")

        if s.empty:
            st.warning("No hay datos de backtesting para esa combinación.")
        else:
            fig = go.Figure()
            fig.add_scatter(x=s["date"], y=s["sales"], name="Real", mode="lines+markers")
            fig.add_scatter(x=t["date"], y=t["sales"], name="Predicción", mode="lines+markers",
                            line=dict(dash="dash"))
            fig.update_layout(title=f"Tienda {store} | {family}", hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)

            rmsle = float(np.sqrt(np.mean((np.log1p(s["sales"].clip(lower=0).values)
                                           - np.log1p(t["sales"].clip(lower=0)).values) ** 2)))
            st.metric("RMSLE (esta serie)", f"{rmsle:.4f}")

    st.divider()
    test_pooled_rsmle = info.get("metrics").get("test_pooled_rsmle")
    val_pooled_rsmle = info.get("metrics").get("eval_pooled_rsmle")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("RMSLE agregado (todo el backtesting)", f"{test_pooled_rsmle:.4f}")
    with c2:
        st.metric("RMSLE agregado en validación", f"{val_pooled_rsmle:.4f}")