from forecasting.models import BaseMLModel
from forecasting.metrics import BaseMetric, PooledRmsle

from darts.models import NaiveSeasonal
from darts import TimeSeries
from typing import List, Dict
from datetime import datetime
import numpy as np
import darts

class NaiveModel(BaseMLModel):
    def __init__(self, k: int = 7, n_models: int = 1, horizon: int = 7):
        super().__init__(model_name = "Naive_Model")
        if n_models <= 0:
            raise ValueError("The number of models must be > 0")

        self.k = k
        #self.n_models = n_models
        self.horizon = horizon
        self.info['params'] = {'k': k, 'horizon': horizon, 'n_models': n_models}
        self.models: List[NaiveSeasonal] = []
        self.start: float | int = 0.7
        self.train_length: int | None = None
        self.stride: int | None = None
        self.info.update({'version': "1.0.0", 'darts_version': darts.__version__, 'target_column': 'sales', 'features_columns': ['date','sales']})

    #def _check_n(self, X: List[TimeSeries]) -> None:
    #    if len(X) != self.n_models:
    #        raise ValueError(
    #            f"The number of timeseries ({len(X)}) must equal n_models ({self.n_models})")

    #def build(self) -> None:
    #    self.models = [NaiveSeasonal(K = self.k) for _ in range(self.n_models)]

    def train(self, X_train: List[TimeSeries]) -> None:
        #if not self.models:
        #    raise RuntimeError("You must call 'build()' before calling 'train()'.")
    #    self._check_n(X_train)
        #for model, ts in zip(self.models, X_train):
        for ts in X_train:
            model = NaiveSeasonal(K=self.k)
            model.fit(ts)
            self.models.append(model)
        self.is_trained = True
        self.info.update({'last_training': datetime.now().date(), 'n_samples_train': len(X_train[0])})

    def predict(self, X: List[TimeSeries] | None = None, n: int | None = None) -> List[TimeSeries]:
        """Pronostica los `n` (por defecto `horizon`) días posteriores al final de la
                serie de entrenamiento de cada modelo. `X` se ignora (solo por compatibilidad
                con la interfaz base): un modelo local siempre continúa desde donde terminó su fit."""
        if not self.is_trained:
            raise RuntimeError("You must call 'train()' before calling 'predict()'.")
        n = n or self.horizon
        return [model.predict(n) for model in self.models]

    def backtest(self, X: List[TimeSeries]) -> List[List[TimeSeries]]:
        """Backtesting de darts: el primer pronóstico empieza en `start` (70% por defecto);
        en cada paso se ajusta con los datos previos, se pronostica `horizon`, la ventana
        avanza `stride` y se reentrena. Con train_length=None la ventana de ajuste crece.
        Devuelve, por serie, la lista de pronósticos de cada ventana."""
        #self._check_n(X)
        start_format = 'value' if isinstance(self.start, float) else 'position'
        return [
            model.historical_forecasts(
                series=ts,
                start=self.start,
                start_format=start_format,
                forecast_horizon=self.horizon,
                stride=self.stride,
                train_length=self.train_length,
                retrain=True,
                last_points_only=False,
                overlap_end=False,
                verbose=False,
            )
            for model, ts in zip(self.models, X)
        ]

    def evaluate(self,
                 X_train: List[TimeSeries],
                 X_val: List[TimeSeries] | None = None,
                 metric: BaseMetric | None = None,
                 start: float | int = 0.9, train_length: int | None = None,
                 stride: int | None = 10
                 ) -> Dict[str, float]:

        self.start = start  # float => proporción de la serie; int => posición
        self.train_length = train_length  # None => ventana expansiva
        self.stride = stride or self.horizon  # avance entre ventanas (por defecto, sin solapar)

        if not self.is_trained:
            raise RuntimeError("You must call 'train()' before calling 'evaluate()'.")
        #self._check_n(X_train)
        metric = metric or PooledRmsle()
        name = metric.metric_name

        # 1) Backtesting sobre train: primeras ventanas => train_, últimas => test_
        bt = self.backtest(X_train)  # bt[i][w]
        n_windows = {len(f) for f in bt}
        if len(n_windows) != 1:
            raise ValueError("All series must produce the same number of backtest windows")
        n_windows = n_windows.pop()

        per_window, all_actuals, all_preds = [], [], []
        for w in range(n_windows):
            preds = [forecasts[w] for forecasts in bt]
            actuals = [ts.slice_intersect(p) for ts, p in zip(X_train, preds)]
            per_window.append(float(metric.evaluate(actuals=actuals, preds=preds)))
            all_preds += preds
            all_actuals += actuals


        results = self.info.setdefault('metrics', {})
        value = float(metric.evaluate(actuals=all_actuals, preds=all_preds))
        results['metric_name'] = name
        results['n_windows']: n_windows
        results[f"last_time_evaluated_test"] = datetime.now().date()
        results["params"] = {'start': self.start, 'stride': self.stride, 'train_length': self.train_length}
        results[f'test_{name}'] = round(value,2)
        results[f'test_{name}_stats'] = {
            'mean': round(float(np.mean(per_window)),2),
            'std': round(float(np.std(per_window)),2),
            'min': round(float(np.min(per_window)),2),
            'max': round(float(np.max(per_window)),2),
        }

        # 2) Evaluación opcional sobre el hold-out (debe empezar justo tras X_train)
        if X_val:
            #self._check_n(X_val)
            preds = self.predict()
            actuals = [v.slice_intersect(p) for v, p in zip(X_val, preds)]
            preds = [p.slice_intersect(a) for p, a in zip(preds, actuals)]

            value = float(metric.evaluate(actuals=actuals, preds=preds))
            results[f'val_{name}'] = round(value,2)
            results[f"last_time_evaluated_val"] = datetime.now().date()

        return results







