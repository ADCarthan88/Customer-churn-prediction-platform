from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import logging
from typing import Dict, Any
import os
import sys

# Add project root to path
project_root = os.path.join(os.path.dirname(__file__), '..', '..')
sys.path.append(project_root)

from src.models.ChurnPredictor import ChurnPredictor
from data.DataPreprocessor import DataPreprocessor

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# Global variables for model and preprocessor
model= None
preprocessor = None

def initialize_app():
    """Initialize the application with trained model"""
    global model, preprocessor

    try:
        # Load trained model and processor
        model = ChurnPredictor()
        preprocessor = DataPreprocessor()

        # Try to load existing model
        model_path = os.path.join('models', 'churn_model.pkl')
        if os.path.exists(model_path):
            model.load_model(model_path)
            logging.info("Model loaded successfully")
        else:
            logging.warning("No trained model found. Please train a model first.")  

    except Exception as e:
        logging.error(f"Error initializing app: {e}")

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'model_trained': model.is_trained if model else False})

@app.route('/predict', methods=['POST'])
def predict_churn():
    """Predict customer churn"""
    try:
        if not model or not model.is_trained:
            return jsonify({'error': 'Model not trained'}), 400

        # Get data from request
        data = request.get_json()

        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Convert to DataFrame
        df = pd.DataFrame([data])

        # Preprocess data (assuming preprocessor is fitted)
        X, _ = preprocessor.preprocess(df, target_col='churn')

        # Make prediction
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0]

        result = {
            'customer_id': data.get('customer_id', 'unknown'),
            'churn_prediction': int(prediction),
            'churn_probability': float(probability),
            'risk_level': 'High' if probability > 0.7 else 'Medium' if probability > 0.3 else 'Low'
        }

        return jsonify(result)
    
    except Exception as e:
        logging.error(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500
    
@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Batch prediction for multiple customers"""
    try:
        if not model or not model.is_trained:
            return jsonify({'error': 'Model not trained'}), 400


        data = request.get_json()

        if not data or 'customers' not in data:
            return jsonify({'error': 'No customer data provided'}), 400

        # Convert to DataFrame
        df = pd.DataFrame(data['customers'])

        # Preprocess data
        X, _ = preprocessor.preprocess(df, target_col='churn')

        # Make predictions
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)

        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            results.append({
                'customer_id': data['customers'][i].get('customer_id', f'customer_{i}'),
                'churn_prediction': int(pred),
                'churn_probability': float(prob),
                'risk_level': 'High' if prob > 0.7 else 'Medium' if prob > 0.3 else 'Low'
            })

        return jsonify({'predictions': results})

    except Exception as e:
        logging.error(f"Batch prediction error: {e}")
        return jsonify({'error': str(e)}), 500
    
if __name__ == '__main__':
    initialize_app()
    app.run(debug=True, host='0.0.0.0', port=5000)
