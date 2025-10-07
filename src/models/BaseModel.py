from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Any, Dict, Tuple

class BaseModel(ABC):
    """Abstract base class for all models"""

    def __init__(self):
        self.model = None
        self.is_trained = False

    @abstractmethod
    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Train the model"""
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions"""
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probabilities"""
        pass

    @abstractmethod
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """Evaluate model performance"""
        pass

    @abstractmethod
    def save_model(self, filepath: str) -> None:
        """Save the trained model"""
        pass

    @abstractmethod
    def load_model(self, filepath: str) -> None:
        """Load a trained model"""
        pass