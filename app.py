"""
Flask API for Loan Default Prediction Engine
Provides REST endpoints for making predictions
"""

from flask import Flask, request, jsonify
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config.config import *
from src.prediction import LoanDefaultPredictor

# Initialize Flask app
app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# Load model globally
try:
    predictor = LoanDefaultPredictor(
        model_path=str(MODELS_DIR / 'Logistic Regression_model.pkl'),
        scaler_path=str(MODELS_DIR / 'scaler.pkl'),
        encoders_path=str(MODELS_DIR / 'label_encoders.pkl')
    )
    MODEL_LOADED = True
except Exception as e:
    print(f"Warning: Could not load model: {e}")
    MODEL_LOADED = False


# API Endpoints

@app.route('/', methods=['GET'])
def home():
    """Health check and API information"""
    return jsonify({
        'status': 'running',
        'service': 'Loan Default Prediction Engine',
        'version': '1.0.0',
        'endpoints': {
            'health': 'GET /',
            'predict_single': 'POST /predict',
            'predict_batch': 'POST /predict/batch',
            'model_info': 'GET /model/info'
        }
    }), 200


@app.route('/model/info', methods=['GET'])
def model_info():
    """Get information about the loaded model"""
    if not MODEL_LOADED:
        return jsonify({'error': 'Model not loaded'}), 503
    
    return jsonify({
        'status': 'loaded',
        'model_type': 'XGBoost',
        'framework': 'scikit-learn',
        'features': len(NUMERICAL_FEATURES + CATEGORICAL_FEATURES),
        'numerical_features': NUMERICAL_FEATURES,
        'categorical_features': CATEGORICAL_FEATURES,
        'output_classes': ['No Default', 'Default']
    }), 200


@app.route('/predict', methods=['POST'])
def predict_single():
    """
    Make prediction for a single loan application
    
    Expected JSON format:
    {
        "age": 35,
        "income": 75000,
        "loan_amount": 150000,
        ...
    }
    """
    if not MODEL_LOADED:
        return jsonify({'error': 'Model not loaded'}), 503
    
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Validate required features
        all_features = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
        missing_features = [f for f in all_features if f not in data]
        
        if missing_features:
            return jsonify({
                'error': 'Missing features',
                'missing': missing_features
            }), 400
        
        # Make prediction
        result = predictor.predict(data, return_probability=True)
        
        return jsonify({
            'status': 'success',
            'prediction': result['prediction'][0],
            'probability': float(result['probability'][0]),
            'confidence': float(result['confidence'][0]),
            'risk_level': 'HIGH' if result['probability'][0] > 0.6 else 'MEDIUM' if result['probability'][0] > 0.4 else 'LOW'
        }), 200
    
    except Exception as e:
        return jsonify({
            'error': 'Prediction failed',
            'message': str(e)
        }), 500


@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Make predictions for multiple loan applications
    
    Expected JSON format:
    {
        "applications": [
            {"age": 35, "income": 75000, ...},
            {"age": 42, "income": 85000, ...}
        ]
    }
    """
    if not MODEL_LOADED:
        return jsonify({'error': 'Model not loaded'}), 503
    
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data or 'applications' not in data:
            return jsonify({'error': 'Invalid request format'}), 400
        
        applications = data['applications']
        
        if not isinstance(applications, list):
            return jsonify({'error': 'Applications must be a list'}), 400
        
        if len(applications) > 1000:
            return jsonify({'error': 'Maximum 1000 applications per request'}), 400
        
        # Convert to DataFrame
        df = pd.DataFrame(applications)
        
        # Make predictions
        result = predictor.predict(df, return_probability=True)
        
        # Prepare response
        predictions = []
        for i in range(len(df)):
            predictions.append({
                'application_id': i,
                'prediction': result['prediction'][i],
                'probability': float(result['probability'][i]),
                'confidence': float(result['confidence'][i]),
                'risk_level': 'HIGH' if result['probability'][i] > 0.6 else 'MEDIUM' if result['probability'][i] > 0.4 else 'LOW'
            })
        
        return jsonify({
            'status': 'success',
            'total_applications': len(predictions),
            'predictions': predictions
        }), 200
    
    except Exception as e:
        return jsonify({
            'error': 'Batch prediction failed',
            'message': str(e)
        }), 500


@app.route('/health', methods=['GET'])
def health():
    """Kubernetes-style health check"""
    return jsonify({
        'status': 'ready' if MODEL_LOADED else 'not_ready',
        'model_loaded': MODEL_LOADED
    }), 200 if MODEL_LOADED else 503


# Error handlers

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500


# Run the app
if __name__ == '__main__':
    print("""
    ╔════════════════════════════════════════════════════════╗
    ║  Loan Default Prediction Engine - Flask API Server     ║
    ║  Running on http://localhost:5000                      ║
    ╚════════════════════════════════════════════════════════╝
    
    Available Endpoints:
    - GET  /                      - API info
    - GET  /health               - Health check
    - GET  /model/info           - Model information
    - POST /predict              - Single prediction
    - POST /predict/batch        - Batch predictions
    """)
    
    app.run(debug=False, host='0.0.0.0', port=5000)
