import streamlit as st
from wcwidth import width

from forecasting.dashboard.utils import load_df


def page_intro():
    st.title("📈 Favorita: pronostico de ventas")
    st.markdown(
        """
### El problema
**Corporación Favorita** es una cadena de supermercados de Ecuador. En la competencia
*Store Sales - Time Series Forecasting* (Kaggle) el objetivo es pronosticar las ventas
diarias de **33 familias de productos** en **54 tiendas**, para los **16 días** siguientes
al final de los datos de entrenamiento.

### Los datos
- **Ventas diarias** por tienda y familia (`sales`) y numero de articulos en promocion (`onpromotion`).
- **Tiendas**: ciudad, estado, tipo y cluster.
- **Feriados** nacionales, regionales y locales (con su efecto sobre las ventas).
- **Precio del petroleo**: Ecuador es una economia dependiente del crudo.

### Metrica
**RMSLE** (Root Mean Squared Logarithmic Error), que penaliza errores relativos y
no permite predicciones negativas.

### Enfoque
Un baseline estacional (**Naive**) y modelos globales (**LightGBM**) entrenados sobre
`log1p(sales)`, con covariables estaticas (tienda, familia) y feriados como covariables
de futuro. La evaluacion usa backtesting con ventana expansiva.
        """
    )

    df = load_df()
    c1, c2, c3, c4 = st.columns([0.1,0.1,0.1,0.7])
    c1.metric("Tiendas", df["store_nbr"].nunique())
    c2.metric("Familias", df["family"].nunique())
    c3.metric("Filas", f"{len(df):,}")
    c4.metric("Rango", f"{df['date'].min():%Y-%m-%d} → {df['date'].max():%Y-%m-%d}")
    st.info("Usa la barra de navegación para explorar los datos, los modelos y las predicciones.")