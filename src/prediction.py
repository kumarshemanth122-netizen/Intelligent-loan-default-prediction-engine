"""
Prediction module for making predictions on new data
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config.config import *
from src.data_preprocessor import DataPreprocessor


class LoanDefaultPredictor:
    """
    Class to make predictions on new loan applications
    """
    
    def __init__(self, model_path, scaler_path=None, encoders_path=None):
        """
        Initialize the predictor with saved model and transformers
        
        Parameters:
        -----------
        model_path : str
            Path to the saved model
        scaler_path : str
            Path to the saved scaler
        encoders_path : str
            Path to the saved label encoders
        """
        self.model = joblib.load(model_path)
        self.preprocessor = DataPreprocessor()
        
        if scaler_path and Path(scaler_path).exists():
            self.preprocessor.scaler = joblib.load(scaler_path)
        
        if encoders_path and Path(encoders_path).exists():
            self.preprocessor.label_encoders = joblib.load(encoders_path)
        
        print("✓ Predictor initialized successfully")
    
    def preprocess_new_data(self, data):
        """
        Preprocess new data for prediction
        
        Parameters:
        -----------
        data : pd.DataFrame or dict
            New data for prediction
            
        Returns:
        --------
        pd.DataFrame
            Preprocessed data
        """
        if isinstance(data, dict):
            data = pd.DataFrame([data])
        
        # Ensure all required columns are present
        for col in NUMERICAL_FEATURES + CATEGORICAL_FEATURES:
            if col not in data.columns:
                raise ValueError(f"Missing required feature: {col}")
        
        data_processed = data.copy()
        
        # Handle missing values
        for col in NUMERICAL_FEATURES:
            if data_processed[col].isnull().any():
                data_processed[col].fillna(data_processed[col].median(), inplace=True)
        
        for col in CATEGORICAL_FEATURES:
            if data_processed[col].isnull().any():
                data_processed[col].fillna(data_processed[col].mode()[0], inplace=True)
        
        # Encode categorical features
        for col in CATEGORICAL_FEATURES:
            if col in self.preprocessor.label_encoders:
                data_processed[col] = self.preprocessor.label_encoders[col].transform(
                    data_processed[col].astype(str)
                )
        
        # Select only required features
        data_processed = data_processed[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
        
        # Scale features
        data_scaled = self.preprocessor.scaler.transform(data_processed)
        data_scaled = pd.DataFrame(data_scaled, columns=data_processed.columns)
        
        return data_scaled
    
    def predict(self, data, return_probability=True):
        """
        Make prediction on new data
        
        Parameters:
        -----------
        data : pd.DataFrame or dict
            New data for prediction
        return_probability : bool
            If True, return prediction probabilities
            
        Returns:
        --------
        dict
            Dictionary with predictions
        """
        # Preprocess data
        data_processed = self.preprocess_new_data(data)
        
        # Make predictions
        predictions = self.model.predict(data_processed)
        
        result = {
            'default_risk': predictions,
            'prediction': ['HIGH RISK' if p == 1 else 'LOW RISK' for p in predictions]
        }
        
        if return_probability:
            probabilities = self.model.predict_proba(data_processed)
            result['probability'] = probabilities[:, 1]
            result['confidence'] = np.max(probabilities, axis=1)
        
        return result
    
    def predict_batch(self, filepath):
        """
        Make predictions on a batch of data from CSV
        
        Parameters:
        -----------
        filepath : str
            Path to CSV file with new data
            
        Returns:
        --------
        pd.DataFrame
            Predictions with probabilities
        """
        data = pd.read_csv(filepath)
        predictions = self.predict(data, return_probability=True)
        
        results_df = data.copy()
        results_df['default_prediction'] = predictions['prediction']
        results_df['default_probability'] = predictions['probability']
        results_df['confidence'] = predictions['confidence']
        
        return results_df


def batch_predict(model_path, data_path, output_path=None):
    """
    Convenience function for batch prediction
    
    Parameters:
    -----------
    model_path : str
        Path to the saved model
    data_path : str
        Path to input CSV file
    output_path : str
        Path to save predictions (optional)
    """
    predictor = LoanDefaultPredictor(model_path)
    results = predictor.predict_batch(data_path)
    
    if output_path:
        results.to_csv(output_path, index=False)
        print(f"✓ Predictions saved to {output_path}")
    
    return results
