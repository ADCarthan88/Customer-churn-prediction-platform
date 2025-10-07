import pandas as pd
import numpy as np
from typing import Tuple, Optional
import logging

class DataLoader:
    """Handle data loading and basic validation"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def load_csv(self, filepath: str) -> pd.DataFrame:
        """Load data from CSV file"""
        try:
            df = pd.read_csv(filepath)
            self.logger.info(f"Data loaded successfully: {df.shape}")
            return df
        except Exception as e:
            self.logger.error(f"Error loading data: {e}")
            raise

    def generate_sample_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """Generate sample customer data for testing"""
        np.random.seed(42)

        data = {
            'customer_id': list(range(1, n_samples + 1)),
            'tenure': np.random.randint(1, 72, n_samples),
            'monthly_charges': np.random.uniform(20, 120, n_samples),
            'total_charges': np.random.uniform(100, 8000, n_samples),
            'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
            'payment_method': np.random.choice(['Electronic check', 'Mailed check', 'Bank tranfer', 'Credit card'], n_samples),
            'internet_service': np.random.choice(['Yes', 'No'], n_samples),
            'online_security': np.random.choice(['Yes', 'No'], n_samples),
            'tech_support': np.random.choice(['Yes', 'No'], n_samples),
            'streaming_tv': np.random.choice(['Yes', 'No'], n_samples),
            'paperless_billing': np.random.choice(['True', 'False'], n_samples),
            'senior_citizen': np.random.choice([0, 1], n_samples),
        }        

        # Generate churn based on some logic
        churn_prob = (
            (data['contract_type'] == 'Month-to-month') * 0.4 +
            (data['tenure'] < 12) * 0.3 +  
            (data['monthly_charges'] > 80) * 0.2
        )
        data['churn'] = np.random.binomial(1, np.clip(churn_prob, 0, 0.8), n_samples)

        return pd.DataFrame(data)