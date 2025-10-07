import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, List
import logging

class DataPreprocessor:
    """Handle data preprocessing and feature engineering"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = None
        self.logger = logging.getLogger(__name__)
    
    def preprocess(self, df: pd.DataFrame, target_col: str = 'churn') -> Tuple[pd.DataFrame, pd.Series]:
        """Complete preprocessing pipeline"""
        df_processed = df.copy()
        
        # Handle missing values
        df_processed = self._handle_missing_values(df_processed)
        
        # Feature engineering
        df_processed = self._feature_engineering(df_processed)
        
        # Encode categorical variables
        df_processed = self._encode_categorical(df_processed, target_col)
        
        # Separate features and target
        X = df_processed.drop(columns=[target_col, 'customer_id'], errors='ignore')
        y = df_processed[target_col]
        
        # Scale numerical features
        X = self._scale_features(X)
        
        self.feature_columns = X.columns.tolist()
        return X, y
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset"""
        # Fill numerical missing values with median
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            df[col].fillna(df[col].median(), inplace=True)
        
        # Fill categorical missing values with mode
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown', inplace=True)
        
        return df
    
    def _feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create new features"""
        # Average monthly charges
        if 'total_charges' in df.columns and 'tenure' in df.columns:
            df['avg_monthly_charges'] = df['total_charges'] / (df['tenure'] + 1)
        
        # Tenure groups
        if 'tenure' in df.columns:
            df['tenure_group'] = pd.cut(df['tenure'], 
                                      bins=[0, 12, 24, 36, 72], 
                                      labels=['0-1Y', '1-2Y', '2-3Y', '3Y+'])
        
        # Charges per service indicator
        if 'monthly_charges' in df.columns:
            df['high_charges'] = (df['monthly_charges'] > df['monthly_charges'].quantile(0.75)).astype(int)
        
        return df
    
    def _encode_categorical(self, df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """Encode categorical variables"""
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        categorical_cols = [col for col in categorical_cols if col != target_col]
        
        for col in categorical_cols:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
            else:
                df[col] = self.label_encoders[col].transform(df[col].astype(str))
        
        return df
    
    def _scale_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Scale numerical features"""
        numerical_cols = X.select_dtypes(include=[np.number]).columns
        
        if len(numerical_cols) > 0:
            if not hasattr(self.scaler, 'scale_'):
                X[numerical_cols] = self.scaler.fit_transform(X[numerical_cols])
            else:
                X[numerical_cols] = self.scaler.transform(X[numerical_cols])
        
        return X
    
    def split_data(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42) -> Tuple:
        """Split data into train and test sets"""
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)