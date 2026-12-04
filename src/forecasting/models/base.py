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

    @abstractmethod
    def train(self, X_train: Any, future_covs: Any) -> None:
        """Fit the model to the training data."""
        pass

    @abstractmethod
    def predict(self, X: Any, future_covs: Any) -> Any:
        """Generate predictions for new data."""
        pass

    @abstractmethod
    def backtest(self, X: Any, future_covs: Any) -> List[Any]:
        pass

    @abstractmethod
    def evaluate(self, X_train: Any, X_test: Any, metric: Any) -> dict[str, float]:
        """Evaluate the model and return a dictionary of metrics."""
        pass

    def save(self, filepath: str | Path) -> None:
        """Serialize the trained model to disk."""
        if not self.is_trained:
            raise ValueError("Cannot save an untrained model.")
        filename = Path(filepath) / f'{self.model_name}.joblib'
        joblib.dump(self, filename)

    def load(self, filepath: str | Path) -> None:
        """Load a serialized model from disk."""
        filename = Path(filepath) / f'{self.model_name}.joblib'
        self.model = joblib.load(filename)
        self.is_trained = True
