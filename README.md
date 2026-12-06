# Pronóstico de ventas de Favorita: sistema de punta a punta

Sistema contenerizado que pronosti ca las ventas diarias de la cadena de supermercados **Corporación Favorita** (Ecuador). Incluye un ETL, una base de datos PostgreSQL, una API (FastAPI) que aloja los modelos y un tablero (Streamlit) para explorar los datos, revisar el desempeño de los modelos y generar predicciones.

## Descripción del problema

**Corporación Favorita** es una gran cadena de supermercados de Ecuador. Planear inventario con ventas mal pronosticadas tiene un costo directo: el exceso de existencias inmoviliza capital y echa a perder producto perecedero, y el faltante pierde ventas y clientes.

Este proyecto aborda la competencia de Kaggle [*Store Sales – Time Series Forecasting*](https://www.kaggle.com/competitions/store-sales-time-series-forecasting): predecir las **ventas diarias de 33 familias de productos en 54 tiendas** para los **16 días siguientes** al final de los datos de entrenamiento. En total son 1.782 series de tiempo (54 × 33).

Qué hace difícil el problema:

- **Muchas series a la vez.** Hay que pronosticar cada combinación tienda-familia, con escalas muy distintas.
- **Demanda intermitente.** Varias familias tienen muchos días con ventas en cero.
- **Efecto del calendario.** Los feriados nacionales, regionales y locales cambian el comportamiento de ventas, y a veces coinciden dos el mismo día.
- **Promociones y contexto económico.** Las promociones, el precio del petróleo (Ecuador es una economía dependiente del crudo) y los días de pago del sector público (el 15 y el último día de cada mes) afectan el consumo.
- **Eventos extraordinarios.** El terremoto del 16 de abril de 2016 alteró las ventas durante varias semanas.

## Datos

Los datos son públicos y provienen de la competencia de Kaggle. El periodo de entrenamiento va del **2013-01-01 al 2017-08-15** (3.000.888 filas) y el periodo a pronosticar son los 16 días siguientes (2017-08-16 al 2017-08-31).

| Archivo | Contenido | Columnas principales |
| --- | --- | --- |
| `train.csv` | Ventas diarias por tienda y familia | `id`, `date`, `store_nbr`, `family`, `sales`, `onpromotion` |
| `test.csv` | Fechas, tiendas y familias a pronosticar (sin ventas) | `id`, `date`, `store_nbr`, `family`, `onpromotion` |
| `stores.csv` | Atributos de las tiendas | `store_nbr`, `city`, `state`, `type`, `cluster` |
| `oil.csv` | Precio diario del petróleo | `date`, `dcoilwtico` |
| `holidays_events.csv` | Feriados y eventos | `date`, `type`, `locale`, `locale_name`, `description`, `transferred` |
| `transactions.csv` | Número de transacciones por tienda y día | `date`, `store_nbr`, `transactions` |

Detalles de las columnas:

- **`sales`**: ventas totales de la familia en la tienda ese día. Puede ser fraccionaria, porque algunos productos se venden por peso (por ejemplo, 1,5 kg de queso).
- **`onpromotion`**: número de artículos de la familia en promoción ese día.
- **`type` y `cluster`**: tipo de tienda y agrupación de tiendas similares.
- **`locale`**: ámbito del feriado (`National`, `Regional` o `Local`). `locale_name` es el país, el estado o la ciudad a la que aplica.
- **`transferred`**: un feriado transferido cae oficialmente en un día, pero se celebró en otro. El día al que se movió aparece como una fila de tipo `Transfer`.

### Preparación de los datos

- Cada serie se completa a frecuencia diaria con ceros en las fechas faltantes (por ejemplo, el 25 de diciembre no tiene registros).
- Los feriados se unen a cada tienda según su jerarquía: los nacionales por fecha, los regionales por fecha y estado, y los locales por fecha y ciudad. Resultan tres indicadores independientes (`is_local`, `is_regional`, `is_national`), de modo que un día puede tener más de uno. Los feriados transferidos no se marcan en su fecha original.

## Métrica de evaluación

La métrica es el **RMSLE** (*Root Mean Squared Logarithmic Error*), la misma de la competencia:


$$
RMSLE = \sqrt{\frac{1}{N}\sum_{i=1}^{N} ( ln(1 + \hat{y}_i) − ln(1 + y_i) )^2}
$$

donde $\hat{y}_i$ es la venta pronosticada, $y_i$ la real y $N$ el número total de puntos serie-día. Por qué se usa:

- Mide el **error relativo**, por lo que una tienda grande y una pequeña pesan de forma comparable.
- **Penaliza más la subestimación** que la sobreestimación del mismo tamaño.
- No admite valores negativos, por eso las predicciones se recortan a cero.
- Si se entrena sobre `log(1 + ventas)`, minimizar el error cuadrático equivale a minimizar el RMSLE.

Menor es mejor. Todas las métricas se calculan **en la escala original de ventas**, para que sean comparables entre modelos. 

## Modelos y validación

| Modelo             | Tipo              | Descripción |
|--------------------|-------------------| --- |
| `Naive`            | Línea base, local | `NaiveSeasonal` de Darts (K = 7): repite la última semana de cada serie. |
| `LinearRegression` | Global            | Un solo modelo para las 1.782 series, con rezagos del objetivo, covariables estáticas (tienda, familia, ciudad, estado, tipo y clúster) y covariables de futuro (promociones y feriados). |
| `LightGBM`         | Global            | Un solo modelo para las 1.782 series, con rezagos del objetivo, covariables estáticas (tienda, familia, ciudad, estado, tipo y clúster) y covariables de futuro (promociones y feriados). |

La validación respeta el orden temporal: se usa **backtesting con ventana expansiva**. El primer pronóstico empieza en una fracción de la serie, el modelo se ajusta con los datos previos, pronostica 16 días, la ventana avanza y se reentrena. Además se reserva el tramo final como conjunto de validación (*hold-out*). Los resultados se guardan con los prefijos `test_<métrica>` (backtesting) y `eval_<métrica>` (hold-out).

El modelo LightGBM se ajustó usando optuna para el ajuste de sus hiperparámetros.

### Resultados

| Modelo        | RMSLE backtesting | RMSLE hold-out |
|---------------|-------------------|----------------|
| Naive (K = 7) | 0.87              | 1.17           |
| LinearRegression | 0.63              | 0.73           |
| LightGBM      | 0.74              | 0.53           |


## Arquitectura

```
Usuario → Frontend (Streamlit :8501) → API (FastAPI :8000) → modelo (models/) + PostgreSQL ← ETL ← datalake/
```

| Componente | Tecnología | Función |
| --- | --- | --- |
| `datalake/` | Archivos | Datos crudos de Kaggle (`datalake/raw`). |
| ETL | Python | Limpia los datos y los carga en la base de datos. |
| Base de datos | PostgreSQL | Almacena ventas, tiendas, feriados y predicciones. |
| API | FastAPI (puerto 8000) | Consulta datos, carga los modelos de `models/`, predice y sirve métricas. |
| Tablero | Streamlit (puerto 8501) | Visualiza datos y modelos y solicita predicciones. |
| Orquestación | Docker Compose | Levanta todos los servicios con un solo comando. |

El tablero se comunica **exclusivamente con la API**, y solo la API accede a los modelos y a la base de datos. Con la API en marcha, su documentación interactiva está en http://localhost:8000/docs.

## Cómo usar

### Requisitos

- [Docker](https://docs.docker.com/get-docker/) con Docker Compose.
- [Poetry](https://python-poetry.org/docs/#installation), para el entrenamiento local de los modelos.
- Una cuenta en [Kaggle](https://www.kaggle.com/), para descargar los datos.

### 1. Instalar poetry

Este proyecto usa poetry como gestor de paquetes. Para instalarlo sigue estas instrucciones o la [guía oficial](https://python-poetry.org/docs/#installation).

Reemplaza `/ruta/a/poetry` por el directorio donde quieres que quede instalado poetry:

```bash
export VENV_PATH="/ruta/a/poetry"
python3 -m venv $VENV_PATH
$VENV_PATH/bin/pip install -U pip setuptools
$VENV_PATH/bin/pip install poetry
```

Agrega poetry al path:

```bash
export PATH="$PATH:$VENV_PATH/bin"
```

### 2. Descargar datos y entrenar modelos

Para descargar los datos hace falta una cuenta de Kaggle. Una vez creada, tienes dos opciones.

**Opción A: descarga manual.** Descarga los datos desde https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data, déjalos en `datalake/raw` y ejecuta desde la carpeta raíz del proyecto:

```bash
bash init_data.sh
```

**Opción B: descarga automática.** Genera un token de Kaggle y guárdalo en el archivo `.env`, o expórtalo con `export KAGGLE_API_TOKEN=tu_token_de_kaggle`. Luego ejecuta:

```bash
bash init_no_data.sh
```

Ambos scripts preparan los datos y entrenan los modelos, que quedan guardados en `models/`.

### 3. Arranque

Para construir e iniciar todos los servicios:

```bash
docker compose up --build
```

### 4. Tablero

En un navegador abre http://localhost:8501/. Navega por la app con el panel izquierdo:

- **Introducción:** breve contexto del problema.
- **Datos:** visualizaciones de las series de ventas, el petróleo, las distribuciones por tienda y familia, y el efecto de promociones y feriados.
- **Modelos:** modelos disponibles, su ficha descriptiva, sus métricas y algunas predicciones frente a los valores reales.
- **Predicciones:** predicciones con alguno de los modelos para un número de días desde 1 hasta 16.

> **Nota:** por la forma como SQLAlchemy maneja las inserciones en grupo, las predicciones no se guardarán en la base de datos si n < 3.

## Detener y limpiar

```bash
docker compose down        # detiene los servicios
docker compose down -v     # además elimina los volúmenes (incluida la base de datos)
```

## Capturas
### Optimización de hiperparámetros con mlflow

![Captura de pantalla_20261205_133453.png](capturas/Captura%20de%20pantalla_20261205_133453.png)

### Endpoints de la API
![Captura de pantalla_20261205_135752.png](capturas/Captura%20de%20pantalla_20261205_135752.png)

### Tablero I: Introducción
![Captura de pantalla_20261205_135856.png](capturas/Captura%20de%20pantalla_20261205_135856.png)

### Tablero II: Visualización de datos
![Captura de pantalla_20261205_135922.png](capturas/Captura%20de%20pantalla_20261205_135922.png)

### Tablero III: Modelos
![Captura de pantalla_20261205_184941.png](capturas/Captura%20de%20pantalla_20261205_184941.png)

### Tablero IV: Predicciones

![Captura de pantalla_20261205_185020.png](capturas/Captura%20de%20pantalla_20261205_185020.png)

## Referencias

- Competencia de Kaggle: [Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting).
- [Darts](https://unit8co.github.io/darts/): librería de series de tiempo usada para los modelos.
- [LightGBM](https://lightgbm.readthedocs.io/), [FastAPI](https://fastapi.tiangolo.com/) y [Streamlit](https://docs.streamlit.io/).
