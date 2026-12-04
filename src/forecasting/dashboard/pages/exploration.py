import streamlit as st
import plotly.express as px
from forecasting.dashboard.utils import load_df, load_oil
import numpy as np


def page_data():
    st.title("📊 Exploración de datos")
    df = load_df()

    c1, c2, c3 = st.columns([1, 1, 1])
    pairs = df[['store_nbr', 'family']].drop_duplicates()

    stores = ["Todas"] + sorted(pairs["store_nbr"].unique().tolist())
    store = c1.selectbox("Tienda", stores)

    families = ["Todas"] + sorted(pairs["family"].unique().tolist())
    families = families if store == "Todas" else pairs[pairs.store_nbr == store].family.tolist()

    family = c2.selectbox("Familia", families)
    freq = c3.radio("Agregación", ["Diaria", "Semanal", "Mensual"], horizontal=True)

    sub = df
    if store != "Todas":
        sub = sub[sub["store_nbr"] == store]
    if family != "Todas":
        sub = sub[sub["family"] == family]

    rule = {"Diaria": "D", "Semanal": "W", "Mensual": "MS"}[freq]
    ts = sub.set_index("date")["sales"].resample(rule).sum().reset_index()

    tab1, tab2, tab3, tab4 = st.tabs(["Serie de tiempo", "Petróleo", "Distribuciones", "Promociones y feriados"])

    with tab1:
        fig = px.line(ts, x="date", y="sales",
                      title=f"Ventas ({freq.lower()}) | tienda: {store} | familia: {family}")
        fig.update_xaxes(rangeslider_visible=True)
        st.plotly_chart(fig, width='stretch')

    with tab2:
        oil = load_oil()
        fig = px.line(oil, x="date", y="oil_price", title="Precio del petróleo (WTI)")
        st.plotly_chart(fig, width='stretch')
        daily = df.groupby("date")["sales"].sum().reset_index().merge(oil, on="date", how="inner")
        fig2 = px.scatter(daily, x="oil_price", y="sales", opacity=0.4,
                          title="Ventas totales diarias vs precio del petróleo")
        st.plotly_chart(fig2, width='stretch')

    with tab3:
        a, b = st.columns(2)
        by_store = df.groupby("store_nbr")["sales"].sum().reset_index()
        by_store["store_nbr"] = by_store["store_nbr"].astype(str)
        a.plotly_chart(px.bar(by_store, x="store_nbr", y="sales", title="Ventas totales por tienda"),
                       width='stretch')
        by_fam = df.groupby("family")["sales"].sum().sort_values().reset_index()
        b.plotly_chart(px.bar(by_fam, x="sales", y="family", orientation="h",
                              title="Ventas totales por familia"), width='stretch')
        c, d = st.columns(2)
        c.plotly_chart(px.histogram(sub[sub["sales"] > 0], x="sales", nbins=60, log_y=True,
                                    title="Distribución de ventas diarias (selección, ventas > 0)"),
                       width='stretch')
        by_type = df.groupby(["type", "cluster"])["sales"].mean().reset_index()
        d.plotly_chart(px.box(df.sample(min(len(df), 200_000), random_state=0), x="type", y="sales",
                              log_y=True, title="Ventas por tipo de tienda (muestra)"),
                       width='stretch')

    with tab4:
        a, b = st.columns(2)
        promo = sub.assign(promo=sub["onpromotion"] > 0).groupby("promo")["sales"].mean().reset_index()
        a.plotly_chart(px.bar(promo, x="promo", y="sales", title="Venta media: con vs sin promoción (selección)"),
                       width='stretch')
        hol = sub.assign(
            festivo=np.select(
                [sub["is_national"] == 1, sub["is_regional"] == 1, sub["is_local"] == 1],
                ["Nacional", "Regional", "Local"], default="Ninguno"))
        hol = hol.groupby("festivo")["sales"].mean().reset_index()
        b.plotly_chart(px.bar(hol, x="festivo", y="sales", title="Venta media por tipo de feriado (selección)"),
                       width='stretch')