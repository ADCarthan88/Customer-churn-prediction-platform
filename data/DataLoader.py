import pandas as pd
import numpy as np
from typing import Tuple, Optional
import os
import yaml
import logging

class DataLoader:
    """Handle data loading and basic validation"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.logger = logging.getLogger(__name__)
        try:
            with open(config_path, 'r') as file:
                self.config = yaml.safe_load(file)
        except FileNotFoundError:
            self.logger.warning(f"Config file {config_path} not found, using defaults")
            self.config = {
                'data': {
                    'raw_data_path': 'data/',
                    'sample_data_file': 'customer_data.csv'
                }
            }

    def load_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """Load customer data from CSV file"""
        if file_path is None:
            file_path = os.path.join(
                self.config['data']['raw_data_path'],
                self.config['data']['sample_data_file']
            )        

        try:
            df = pd.read_csv(file_path)
            self.logger.info(f"Data loaded successfully. Shape: {df.shape}")
            return df
        except FileNotFoundError:
            # Generate sample data if file doesn't exist
            self.logger.info("Data file not found. Generating sample data...")
            return self.generate_sample_data()
    
    def generate_sample_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """Generate sample customer data for demonstration"""
        np.random.seed(42)

        data = {
            'customer_id': [f'CUST_{i:04d}' for i in range(n_samples)],
            'gender': np.random.choice(['Male', 'Female'], n_samples),
            'senior_citizen': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
            'partner': np.random.choice(['Yes', 'No'], n_samples),
            'dependents': np.random.choice(['Yes', 'No'], n_samples),
            'tenure': np.random.randint(1, 72, n_samples),
            'phone_service': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
            'multiple_lines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples),
            'internet_service': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.4, 0.4, 0.2]),
            'online_security': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'online_backup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'device_protection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'tech_support': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'streaming_tv': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'streaming_movies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.5, 0.3, 0.2]),
            'paperless_billing': np.random.choice(['Yes', 'No'], n_samples),
            'payment_method': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'], n_samples),
            'monthly_charges': np.random.uniform(18.25, 118.75, n_samples),
            'total_charges': np.random.uniform(18.8, 8684.8, n_samples)
        }

        # Generate churn based on business logic
        df_temp = pd.DataFrame(data)
        
        churn_prob = 0.1  # Base probability
        
        # Risk factors increase churn probability
        churn_prob += 0.4 * (df_temp['contract'] == 'Month-to-month').astype(int)
        churn_prob += 0.3 * (df_temp['tenure'] < 12).astype(int)
        churn_prob += 0.2 * (df_temp['monthly_charges'] > df_temp['monthly_charges'].quantile(0.75)).astype(int)
        churn_prob += 0.2 * (df_temp['payment_method'] == 'Electronic check').astype(int)
        churn_prob += 0.1 * (df_temp['senior_citizen'] == 1).astype(int)
        
        # Protective factors decrease churn probability
        churn_prob -= 0.1 * (df_temp['partner'] == 'Yes').astype(int)
        churn_prob -= 0.1 * (df_temp['dependents'] == 'Yes').astype(int)
        churn_prob -= 0.2 * (df_temp['contract'] == 'Two year').astype(int)
        
        churn_prob = np.clip(churn_prob, 0.05, 0.85)
        data['churn'] = np.random.binomial(1, churn_prob, n_samples)

        df = pd.DataFrame(data)

        # Save sample data
        os.makedirs(self.config['data']['raw_data_path'], exist_ok=True)
        sample_path = os.path.join(
            self.config['data']['raw_data_path'],
            self.config['data']['sample_data_file']
        )
        df.to_csv(sample_path, index=False)
        self.logger.info(f"Sample data generated and saved to {sample_path}")

        return df