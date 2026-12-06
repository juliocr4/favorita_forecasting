import numpy as np
from typing import List

from darts import TimeSeries

from forecasting.metrics.base import BaseMetric


class PooledRmsle(BaseMetric):
    def __init__(self):
        super().__init__(metric_name = 'pooled_rsmle')

    def evaluate(self,
            actuals: List[TimeSeries],
            preds: List[TimeSeries]) -> float:
        a = np.concatenate([s.values().ravel() for s in actuals])
        p = np.concatenate([s.values().ravel() for s in preds])
        return np.sqrt(np.mean((np.log1p(np.clip(a=p, a_min=0, a_max=None)) - np.log1p(np.clip(a=a, a_min=0, a_max=None))) ** 2))

class PooledRmse(BaseMetric):
    def __init__(self):
        super().__init__(metric_name = 'pooled_rsmle')

    def evaluate(self,
            actuals: List[TimeSeries],
            preds: List[TimeSeries]) -> float:
        a = np.concatenate([s.values().ravel() for s in actuals])
        p = np.concatenate([s.values().ravel() for s in preds])
        return np.sqrt(np.mean((p - a) ** 2))