from abc import ABC, abstractmethod
from typing import Any
import joblib
from pathlib import Path
from typing import List


class BaseMLModel(ABC):
    def __init__(self, model_name: str, params: dict[str, Any] | None = None):
        self.model_name = model_name
        self.params = params or {}
        self.model: Any = None
        self.is_trained: bool = False
        self.info = {'model': model_name, 'params': params}

    #@abstractmethod
    #def build(self)  -> None:
    #    """Initialize the underlying model architecture or estimator."""
    #    pass

    @abstractmethod
    def train(self, X_train: Any) -> None:
        """Fit the model to the training data."""
        pass

    @abstractmethod
    def predict(self, X: Any) -> Any:
        """Generate predictions for new data."""
        pass

    @abstractmethod
    def backtest(self, X: Any) -> List[Any]:
        pass

    @abstractmethod
    def evaluate(self, X_train: Any, X_test: Any, metric: Any) -> dict[str, float]:
        """Evaluate the model and return a dictionary of metrics."""
        pass

    def save(self, filepath: str | Path) -> None:
        """Serialize the trained model to disk."""
        if not self.is_trained:
            raise ValueError("Cannot save an untrained model.")
        joblib.dump(self, filepath)

    def load(self, filepath: str | Path) -> None:
        """Load a serialized model from disk."""
        self.model = joblib.load(filepath)
        self.is_trained = True
