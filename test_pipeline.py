"""
Simple test script to verify the machine learning pipeline
"""

import sys
import os
sys.path.append(os.getcwd())

from data.DataLoader import DataLoader
from data.DataPreprocessor import DataPreprocessor
from src.models.ChurnPredictor import ChurnPredictor
import logging

def test_pipeline():
    """Test the complete ML pipeline"""
    
    # Setup basic logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    try:
        # Create directories
        os.makedirs('models', exist_ok=True)
        os.makedirs('logs', exist_ok=True)
        os.makedirs('data', exist_ok=True)
        
        logger.info("Starting pipeline test...")
        
        # Load data
        data_loader = DataLoader()
        df = data_loader.generate_sample_data(n_samples=1000)
        logger.info(f"Generated sample data: {df.shape}")
        
        # Preprocess data
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess(df)
        logger.info(f"Preprocessed data: X={X.shape}, y={y.shape}")
        
        # Split data
        X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
        logger.info(f"Split data: train={X_train.shape}, test={X_test.shape}")
        
        # Train model
        model = ChurnPredictor(model_type='random_forest')
        model.train(X_train, y_train)
        logger.info("Model training completed")
        
        # Evaluate
        metrics = model.evaluate(X_test, y_test)
        logger.info(f"Model metrics: {metrics}")
        
        # Save model
        model.save_model('models/test_model.pkl')
        logger.info("Model saved successfully")
        
        logger.info("Pipeline test completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_pipeline()
    sys.exit(0 if success else 1)