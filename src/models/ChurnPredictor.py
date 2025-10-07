import pandas as pd 
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score
from typing import Dict, Any, Optional
import joblib
import logging
import os
from .BaseModel import BaseModel

class ChurnPredictor(BaseModel):
    """Customer churn prediction model"""

    def __init__(self, model_type: str = 'random_forest'):
        super().__init__()
        self.model_type = model_type
        self.logger = logging.getLogger(__name__)
        self._initialize_model()

    def _initialize_model(self):
        """Initialize the specified model"""
        if self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight='balanced'
            )
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                random_state=42,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8
            )    
        elif self.model_type == 'logistic_regression':
            self.model = LogisticRegression(
                random_state=42,
                max_iter=1000,
                class_weight='balanced',
                solver='liblinear'
            )
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Train the model"""
        try:
            self.model.fit(X_train, y_train)
            self.is_trained = True
            self.logger.info(f"Model {self.model_type} trained successfully")
        except Exception as e:
            self.logger.error(f"Error training model: {e}")
            raise

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probabilities"""
        if not self.is_trained:
            raise ValueError("Model must be trained before predicting probabilities")
        return self.model.predict_proba(X)[:, 1] # Return probability of churn

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """Evaluate model performance"""
        predictions = self.predict(X_test)
        probabilities = self.predict_proba(X_test)    

        metrics = {
            'accuracy': accuracy_score(y_test, predictions),
            'precision': precision_score(y_test, predictions),
            'recall': recall_score(y_test, predictions),
            'f1_score': f1_score(y_test, predictions),
            'roc_auc': roc_auc_score(y_test, probabilities)
        }

        return metrics
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance (for tree-based models)"""
        if hasattr(self.model, 'feature_importances_'):
            return dict(zip(range(len(self.model.feature_importances_)),
                        self.model.feature_importances_))
        else:
            return {}

    def save_model(self, filepath: str) -> None:
        """Save the trained model"""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)

        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'is_trained': self.is_trained
        }      
        joblib.dump(model_data, filepath)
        self.logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath: str) -> None:
        """Load a trained model"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.model_type = model_data['model_type']
        self.is_trained = model_data['is_trained']
        self.logger.info(f"Model loaded from {filepath}")


class ModelEnsemble:
    """Ensemble of multiple churn prediction models"""
    
    def __init__(self):
        self.models = {}
        self.weights = {}
        self.is_trained = False
        self.logger = logging.getLogger(__name__)
    
    def add_model(self, name: str, model: ChurnPredictor, weight: float = 1.0):
        """Add a model to the ensemble"""
        self.models[name] = model
        self.weights[name] = weight
        self.logger.info(f"Added model {name} with weight {weight}")
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series):
        """Train all models in the ensemble"""
        self.logger.info("Training ensemble models...")
        
        for name, model in self.models.items():
            self.logger.info(f"Training {name}...")
            model.train(X_train, y_train)
        
        self.is_trained = True
        self.logger.info("Ensemble training completed!")
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict using weighted average of all models"""
        if not self.is_trained:
            raise ValueError("Ensemble must be trained before making predictions")
        
        predictions = []
        weights = []
        
        for name, model in self.models.items():
            pred_proba = model.predict_proba(X)
            predictions.append(pred_proba)
            weights.append(self.weights[name])
        
        # Weighted average
        weighted_predictions = np.average(predictions, axis=0, weights=weights)
        return weighted_predictions
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make binary predictions using ensemble"""
        proba = self.predict_proba(X)
        return (proba > 0.5).astype(int)
    
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """Evaluate ensemble performance"""
        # Individual model performance
        individual_metrics = {}
        for name, model in self.models.items():
            individual_metrics[name] = model.evaluate(X_test, y_test)
        
        # Ensemble performance
        y_pred = self.predict(X_test)
        y_pred_proba = self.predict_proba(X_test)
        
        ensemble_metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        return {
            'ensemble_metrics': ensemble_metrics,
            'individual_metrics': individual_metrics
        }