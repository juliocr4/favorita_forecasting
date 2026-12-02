from abc import ABC, abstractmethod
from typing import Any


class BaseMetric(ABC):
    def __init__(self, metric_name: str):
        self.metric_name = metric_name

    @abstractmethod
    def evaluate(self, actuals: Any, preds: Any) -> float:
        """Initialize the underlying model architecture or estimator."""
        pass
