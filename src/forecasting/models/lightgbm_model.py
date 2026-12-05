"""Modelo global LightGBM (darts) para el pronostico de ventas de Favorita.

Flujo:
    train:    X (original) -> static_tf -> log1p -> fit
    predict:  X (original) -> static_tf -> log1p -> predict -> expm1 -> clip(0)
    backtest: igual que predict, con historical_forecasts (ventana expansiva)
Todas las salidas (predict / backtest / métricas) están en la escala ORIGINAL.
"""
from datetime import datetime
from typing import Dict, List, Sequence
from pathlib import Path
import darts
import numpy as np
from darts import TimeSeries
from darts.dataprocessing.transformers import InvertibleMapper, StaticCovariatesTransformer
from darts.models import LightGBMModel

from forecasting.metrics import BaseMetric, PooledRmsle, PooledRmse
from forecasting.models import BaseMLModel
from forecasting.utils.utils import backtest_to_frame
import mlflow

CAT_COLS = ['store_nbr', 'family', 'city', 'state', 'type']
NUM_COLS = ['cluster']


def _log1p(x):
    return np.log1p(np.clip(x, 0, None))


def _expm1(x):
    return np.clip(np.expm1(x), 0, None)


class LightGBM(BaseMLModel,mlflow.pyfunc.PythonModel):
    def __init__(self,
                 horizon: int = 16,
                 lags: int = 28,
                 past_future_lags: int = 7,
                 model_params: dict | None = None,
                 max_samples_per_ts: int | None = None,
                 backtest_start: float | int = 0.9,
                 backtest_stride: int | None = 32,
                 retrain_every: int = 1,
                 train_length: int | None = None):
        super().__init__(model_name="LightGBM")

        self.horizon = horizon
        self.lags = lags
        self.past_future_lags = past_future_lags            # lags pasados de las covariables de futuro
        self.model_params = {'n_estimators': 200, 'num_leaves': 50, 'max_depth': 10,
                             **(model_params or {})}        # hiperparámetros de LightGBM
        self.max_samples_per_ts = max_samples_per_ts        # es argumento de fit(), no del constructor
        self.backtest_start = backtest_start                # float => proporción de la serie
        self.backtest_stride = backtest_stride or horizon   # None => ventanas contiguas
        self.retrain_every = retrain_every                  # 1 => reentrena en cada ventana
        self.train_length = train_length                    # None => ventana expansiva

        self.model: LightGBMModel | None = None
        self.static_tf: StaticCovariatesTransformer | None = None
        self.target_tf: InvertibleMapper | None = None

        self.info['params'] = {'horizon': horizon, 'lags': lags, 'past_future_lags': past_future_lags,
                               'max_samples_per_ts': max_samples_per_ts, **self.model_params}
        self.info.update({'version': "1.1.0", 'darts_version': darts.__version__,
                          'target_column': 'sales', 'target_transform': 'log1p',
                          'static_covariates': CAT_COLS + NUM_COLS})

    # ------------------------------------------------------------------
    # Construcción y transformaciones
    # ------------------------------------------------------------------
    def _build_model(self) -> LightGBMModel:
        return LightGBMModel(
            lags=self.lags,
            lags_future_covariates=(self.past_future_lags, self.horizon),
            output_chunk_length=self.horizon,
            use_static_covariates=True,
            categorical_static_covariates=CAT_COLS,
            random_state=42,
            verbose=-1,
            **self.model_params,
        )

    def _fit_kwargs(self) -> dict:
        return {} if self.max_samples_per_ts is None else {'max_samples_per_ts': self.max_samples_per_ts}

    def _ensure_transforms(self, x: List[TimeSeries]) -> None:
        """Ajusta las transformaciones si aún no existen (solo codifican categorías y
        aplican log1p: no dependen del tiempo, asi que no hay fuga entre ventanas)."""
        if self.static_tf is None:
            self.static_tf = StaticCovariatesTransformer(cols_cat=CAT_COLS, cols_num=NUM_COLS)
            self.static_tf.fit(x)
            #self.target_tf = InvertibleMapper(_log1p, _expm1)

    def _transform(self, x: List[TimeSeries]) -> List[TimeSeries]:
        self._ensure_transforms(x)
        #return self.target_tf.transform(self.static_tf.transform(x))
        return self.static_tf.transform(x)

    def _to_original(self, predictions_tf: TimeSeries | Sequence[TimeSeries], ref: TimeSeries | List[TimeSeries]):
        """Invierte log1p y recorta a 0. Se restauran las covariables estáticas originales
        (tienda, familia...) para poder agrupar los resultados después."""
        #predictions = self.target_tf.inverse_transform(predictions_tf)
        refs = ref if isinstance(ref, list) else [ref] * len(predictions_tf)
        return [p.with_static_covariates(r.static_covariates) for p, r in zip(predictions_tf, refs)]

    def _check_trained(self) -> None:
        if self.model is None:
            raise RuntimeError("You must call 'train()' first.")

    # ------------------------------------------------------------------
    # Ciclo de vida
    # ------------------------------------------------------------------
    def train(self, x_train: List[TimeSeries], future_covariates: List[TimeSeries]) -> None:
        """`future_covariates` debe cubrir todo el rango de X_train (y el horizonte si luego vas
        a predecir). No se transforman: darts solo usa las covariables estáticas de la serie objetivo."""
        self.static_tf = None                       # reajusta con estos datos
        self.x_ref, self.fut_ref = x_train, future_covariates
        xt = self._transform(x_train)
        self.model = self._build_model()
        self.model.fit(series=xt, future_covariates=future_covariates, **self._fit_kwargs())
        self.is_trained = True
        self.info.update({'last_training': datetime.now(),
                          'n_series': len(x_train),
                          'n_timesteps_train': len(x_train[0]),
                          'future_covariates': future_covariates[0].components.tolist()})

    def predict(self, x: List[TimeSeries] | None = None, future_covariates: List[TimeSeries] | None = None,
                n: int | None = None) -> List[TimeSeries]:
        """Pronostica `n` (por defecto `horizon`) días tras el final de cada serie de `X`.
        Devuelve la escala original de ventas."""
        self._check_trained()
        future_covariates = future_covariates or self.fut_ref
        x = x or self.x_ref
        predictions_tf = self.model.predict(n or self.horizon, series=self._transform(x),
                                     future_covariates=future_covariates)
        return self._to_original(predictions_tf, x)

    def backtest(self, x: List[TimeSeries], future_covariates: List[TimeSeries]) -> List[List[TimeSeries]]:
        """Backtesting de darts con ventana expansiva: el primer pronóstico empieza en
        `backtest_start`; en cada paso se (re)ajusta con lo previo, se pronostica `horizon`
        y la ventana avanza `backtest_stride`. No necesita que el modelo esté entrenado.
        Devuelve, por serie, la lista de pronósticos (escala original)."""
        xt = self._transform(x)
        windows_t = self._build_model().historical_forecasts(
            series=xt,
            future_covariates=future_covariates,
            start=self.backtest_start,
            forecast_horizon=self.horizon,
            stride=self.backtest_stride,
            train_length=self.train_length,
            retrain=self.retrain_every,
            last_points_only=False,
            overlap_end=False,
            fit_kwargs=self._fit_kwargs(),
            verbose=True,
        )
        return [self._to_original(w, x) for w, x in zip(windows_t, x)]

    @staticmethod
    def score_backtest(x: List[TimeSeries], bt: List[List[TimeSeries]],
                        metric: BaseMetric) -> dict:
        n_windows = {len(w) for w in bt}
        if len(n_windows) != 1:
            raise ValueError("All series must produce the same number of backtest windows")
        n_windows = n_windows.pop()

        per_window, all_trues, all_predictions = [], [], []
        for w in range(n_windows):
            predictions = [windows[w] for windows in bt]
            trues = [ts.slice_intersect(p) for ts, p in zip(x, predictions)]
            per_window.append(float(metric.evaluate(actuals=trues, preds=predictions)))
            all_predictions += predictions
            all_trues += trues
        return {'value': float(metric.evaluate(actuals=all_trues, preds=all_predictions)),
                'stats': {'mean': float(np.mean(per_window)), 'std': float(np.std(per_window)),
                          'min': float(np.min(per_window)), 'max': float(np.max(per_window)),
                          'n_windows': n_windows, 'per_window': per_window}}

    # ------------------------------------------------------------------
    # Evaluación
    # ------------------------------------------------------------------
    def evaluate(self, x_train: List[TimeSeries], x_val: List[TimeSeries] | None = None,
                 metric: BaseMetric | None = None, *,
                 future_covariates: List[TimeSeries]) -> Dict[str, float]:
        """test_<metric>: backtesting sobre X_train (ventana expansiva).
        eval_<metric>:   hold-out X_val, con el modelo entrenado con todo X_train (opcional)."""
        metric = metric or PooledRmsle()
        name = metric.metric_name                      # el objeto metric no se modifica
        store = self.info.setdefault('metrics', {})
        results: Dict[str, float] = {}

        bt = self.backtest(x_train, future_covariates)
        scored = self.score_backtest(x_train, bt, metric)
        key = f"test_{name}"
        results[key] = store[key] = scored['value']
        store[f"{key}_stats"] = scored['stats']

        if x_val is not None:
            predictions = self.predict(x_train, future_covariates)
            trues = [v.slice_intersect(p) for v, p in zip(x_val, predictions)]
            predictions = [p.slice_intersect(a) for p, a in zip(predictions, trues)]
            key = f"eval_{name}"
            results[key] = store[key] = float(metric.evaluate(actuals=trues, preds=predictions))

        return results
