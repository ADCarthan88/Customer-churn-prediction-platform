"""
Main training script for the Customer Churn Prediction Platform
"""

import logging
import os
import sys
import pandas as pd
import argparse
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Import modules
try:
    from data.DataLoader import DataLoader
    from data.DataPreprocessor import DataPreprocessor
    from src.models.ChurnPredictor import ChurnPredictor, ModelEnsemble
    import joblib
except ImportError as e:
    print(f"Import error: {e}")
    print("Please ensure you're running from the project root directory")
    sys.exit(1)

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/churn_prediction.log'),
            logging.StreamHandler()
        ]
    )

def create_directories():
    """Create necessary directories"""
    directories = ['models', 'logs', 'data', 'reports']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

def train_single_model(model_type: str = 'random_forest', save_model: bool = True) -> ChurnPredictor:
    """Train a single churn prediction model"""
    logger = logging.getLogger(__name__)
    logger.info(f"Training {model_type} model...")
    
    # Initialize components
    data_loader = DataLoader()
    preprocessor = DataPreprocessor()
    
    # Load data
    df = data_loader.load_data()
    logger.info(f"Loaded data with shape: {df.shape}")
    
    # Preprocess data
    X, y = preprocessor.preprocess(df)
    logger.info(f"Preprocessed data - Features: {X.shape[1]}, Samples: {X.shape[0]}")
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
    logger.info(f"Data split - Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
    
    # Initialize and train model
    model = ChurnPredictor(model_type=model_type)
    model.train(X_train, y_train)
    
    # Evaluate model
    metrics = model.evaluate(X_test, y_test)
    logger.info("Model Performance:")
    for metric, value in metrics.items():
        logger.info(f"  {metric.capitalize()}: {value:.4f}")
    
    # Get detailed report
    detailed_report = model.get_detailed_report(X_test, y_test)
    
    # Cross-validation
    cv_results = model.cross_validate(X_train, y_train)
    logger.info(f"Cross-validation ROC AUC: {cv_results['cv_mean_score']:.4f} (+/- {cv_results['cv_std_score']:.4f})")
    
    # Feature importance
    if model.get_feature_importance() is not None:
        logger.info("Top 10 Feature Importances:")
        top_features = model.get_feature_importance().head(10)
        for _, row in top_features.iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
    
    # Save model and preprocessor
    if save_model:
        model.save_model(f'models/{model_type}_churn_model.pkl')
        joblib.dump(preprocessor, f'models/{model_type}_preprocessor.pkl')
        
        # Save detailed report
        import json
        with open(f'reports/{model_type}_report.json', 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            report_copy = detailed_report.copy()
            if 'confusion_matrix' in report_copy:
                report_copy['confusion_matrix'] = report_copy['confusion_matrix']
            json.dump(report_copy, f, indent=2, default=str)
        
        logger.info(f"Model, preprocessor, and report saved for {model_type}")
    
    return model, metrics

def train_ensemble_model(model_types: list = None, save_model: bool = True) -> ModelEnsemble:
    """Train an ensemble of models"""
    logger = logging.getLogger(__name__)
    
    if model_types is None:
        model_types = ['random_forest', 'gradient_boosting', 'logistic_regression']
    
    logger.info(f"Training ensemble with models: {model_types}")
    
    # Load and prepare data
    data_loader = DataLoader()
    preprocessor = DataPreprocessor()
    
    df = data_loader.load_data()
    X, y = preprocessor.preprocess(df)
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
    
    # Create ensemble
    ensemble = ModelEnsemble()
    
    # Model weights (can be tuned based on individual performance)
    weights = {'random_forest': 1.0, 'gradient_boosting': 1.0, 'logistic_regression': 0.8}
    
    # Add models to ensemble
    for model_type in model_types:
        model = ChurnPredictor(model_type=model_type)
        weight = weights.get(model_type, 1.0)
        ensemble.add_model(model_type, model, weight)
    
    # Train ensemble
    ensemble.train(X_train, y_train)
    
    # Evaluate ensemble
    evaluation_results = ensemble.evaluate(X_test, y_test)
    
    logger.info("Ensemble Performance:")
    for metric, value in evaluation_results['ensemble_metrics'].items():
        logger.info(f"  {metric.capitalize()}: {value:.4f}")
    
    logger.info("Individual Model Performance:")
    for model_name, metrics in evaluation_results['individual_metrics'].items():
        logger.info(f"  {model_name}:")
        for metric, value in metrics.items():
            logger.info(f"    {metric.capitalize()}: {value:.4f}")
    
    # Save ensemble
    if save_model:
        joblib.dump(ensemble, 'models/ensemble_model.pkl')
        joblib.dump(preprocessor, 'models/ensemble_preprocessor.pkl')
        
        # Save evaluation report
        import json
        with open('reports/ensemble_report.json', 'w') as f:
            json.dump(evaluation_results, f, indent=2, default=str)
        
        logger.info("Ensemble model and report saved")
    
    return ensemble, evaluation_results

def compare_models():
    """Compare different model types and select the best one"""
    logger = logging.getLogger(__name__)
    logger.info("Comparing different model types...")
    
    model_types = ['random_forest', 'gradient_boosting', 'logistic_regression']
    results = {}
    
    for model_type in model_types:
        logger.info(f"Training and evaluating {model_type}...")
        model, metrics = train_single_model(model_type, save_model=False)
        results[model_type] = metrics
    
    # Find best model based on F1 score
    best_model_type = max(results, key=lambda x: results[x]['f1_score'])
    best_score = results[best_model_type]['f1_score']
    
    logger.info("Model Comparison Results:")
    for model_type, metrics in results.items():
        logger.info(f"  {model_type}:")
        for metric, value in metrics.items():
            logger.info(f"    {metric}: {value:.4f}")
    
    logger.info(f"Best model: {best_model_type} with F1 score: {best_score:.4f}")
    
    # Train and save the best model
    logger.info(f"Training final {best_model_type} model...")
    final_model, _ = train_single_model(best_model_type, save_model=True)
    
    return best_model_type, results

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Customer Churn Prediction Platform Training')
    parser.add_argument('--mode', 
                       choices=['single', 'ensemble', 'compare', 'all'], 
                       default='single',
                       help='Training mode')
    parser.add_argument('--model-type', 
                       choices=['random_forest', 'gradient_boosting', 'logistic_regression'],
                       default='random_forest',
                       help='Model type for single model training')
    
    args = parser.parse_args()
    
    # Setup
    create_directories()
    setup_logging()
    logger = logging.getLogger(__name__)
    
    try:
        if args.mode == 'single':
            logger.info(f"Training single {args.model_type} model")
            train_single_model(args.model_type)
            
        elif args.mode == 'ensemble':
            logger.info("Training ensemble model")
            train_ensemble_model()
            
        elif args.mode == 'compare':
            logger.info("Comparing all model types")
            compare_models()
            
        elif args.mode == 'all':
            logger.info("Training all models and ensemble")
            # Train individual models
            for model_type in ['random_forest', 'gradient_boosting', 'logistic_regression']:
                train_single_model(model_type)
            
            # Train ensemble
            train_ensemble_model()
            
            # Compare models
            compare_models()
        
        logger.info("Training pipeline completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in training pipeline: {e}")
        raise

if __name__ == "__main__":
    main()