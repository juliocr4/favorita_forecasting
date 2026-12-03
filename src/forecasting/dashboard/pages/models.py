import streamlit as st
import plotly.graph_objects as go
import numpy as np

from forecasting.dashboard.utils import list_models, load_model_card, load_backtest

def page_models():
    st.title("🤖 Modelos")
    name = st.selectbox("Modelo", list_models())

    left, right = st.columns([1, 2])
    with left:
        st.subheader("Ficha del modelo")
        st.json(load_model_card(name))

    with right:
        st.subheader("Predicciones vs reales")
        bt = load_backtest(name)
        c1, c2 = st.columns(2)
        stores = sorted(bt["store_nbr"].unique().tolist())
        families = sorted(bt["family"].unique().tolist())
        store = c1.selectbox("Tienda", stores, key="m_store")
        family = c2.selectbox("Familia", families, key="m_family")

        s = bt[(bt["store_nbr"] == store) & (bt["family"] == family)].sort_values("date")
        if s.empty:
            st.warning("No hay datos de backtesting para esa combinación.")
        else:
            fig = go.Figure()
            fig.add_scatter(x=s["date"], y=s["y_true"], name="Real", mode="lines+markers")
            fig.add_scatter(x=s["date"], y=s["y_pred"], name="Predicción", mode="lines+markers",
                            line=dict(dash="dash"))
            fig.update_layout(title=f"Tienda {store} | {family}", hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)

            rmsle = float(np.sqrt(np.mean((np.log1p(s["y_pred"].clip(lower=0))
                                           - np.log1p(s["y_true"].clip(lower=0))) ** 2)))
            st.metric("RMSLE (esta serie)", f"{rmsle:.4f}")

    st.divider()
    pooled = float(np.sqrt(np.mean((np.log1p(bt["y_pred"].clip(lower=0))
                                    - np.log1p(bt["y_true"].clip(lower=0))) ** 2)))
    st.metric("RMSLE agregado (todo el backtesting)", f"{pooled:.4f}")