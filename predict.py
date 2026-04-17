"""
Prediction script for making predictions on new loan applications
"""

import sys
from pathlib import Path
import pandas as pd

project_root = Path(__file__).parent
sys.path.append(str(project_root))

from config.config import *
from src.prediction import LoanDefaultPredictor, batch_predict
from src.utils import generate_sample_data, export_sample_predictions


def predict_single_loan(model_path, scaler_path, encoders_path, loan_data):
    """
    Make prediction for a single loan application
    
    Parameters:
    -----------
    model_path : str
        Path to the trained model
    scaler_path : str
        Path to the scaler
    encoders_path : str
        Path to label encoders
    loan_data : dict
        Dictionary with loan application data
    
    Returns:
    --------
    dict
        Prediction result
    """
    predictor = LoanDefaultPredictor(model_path, scaler_path, encoders_path)
    
    result = predictor.predict(loan_data, return_probability=True)
    
    return result


def predict_batch_from_file(model_path, scaler_path, encoders_path, 
                            input_file, output_file=None):
    """
    Make predictions for a batch of loan applications from CSV
    
    Parameters:
    -----------
    model_path : str
        Path to the trained model
    scaler_path : str
        Path to the scaler
    encoders_path : str
        Path to label encoders
    input_file : str
        Path to input CSV file
    output_file : str
        Path to save predictions (optional)
    
    Returns:
    --------
    pd.DataFrame
        Predictions dataframe
    """
    predictor = LoanDefaultPredictor(model_path, scaler_path, encoders_path)
    
    results = predictor.predict_batch(input_file)
    
    if output_file:
        results.to_csv(output_file, index=False)
        print(f"✓ Predictions saved to {output_file}")
    
    return results


def main():
    """
    Example prediction workflow
    """
    print("\n" + "="*70)
    print("LOAN DEFAULT PREDICTION ENGINE - PREDICTION PIPELINE")
    print("="*70 + "\n")
    
    # Get the latest model
    model_path = MODELS_DIR / 'Logistic Regression_model.pkl'  # Best model from training
    scaler_path = MODELS_DIR / 'scaler.pkl'
    encoders_path = MODELS_DIR / 'label_encoders.pkl'
    
    if not model_path.exists():
        print(f"❌ Model not found at {model_path}")
        print("Please run train.py first to train the model")
        return
    
    print("✓ Model and transformers loaded successfully\n")
    
    # Example 1: Single prediction
    print("-" * 70)
    print("EXAMPLE 1: Single Loan Application Prediction")
    print("-" * 70)
    
    single_loan = {
        'age': 35,
        'income': 75000,
        'loan_amount': 150000,
        'loan_term': 36,
        'interest_rate': 5.5,
        'employment_years': 8,
        'credit_score': 720,
        'marital_status': 'Married',
        'education': 'Bachelor',
        'employment_type': 'Salaried',
        'home_ownership': 'Own',
        'has_credit_history': 'Yes',
        'loan_purpose': 'Home'
    }
    
    print(f"\nLoan Application Details:")
    for key, value in single_loan.items():
        print(f"  • {key}: {value}")
    
    prediction = predict_single_loan(
        str(model_path), str(scaler_path), str(encoders_path), single_loan
    )
    
    print(f"\n📊 PREDICTION RESULT:")
    print(f"  • Default Risk: {prediction['prediction'][0]}")
    print(f"  • Default Probability: {prediction['probability'][0]:.2%}")
    print(f"  • Confidence: {prediction['confidence'][0]:.2%}")
    
    # Example 2: Batch prediction
    print("\n\n" + "-" * 70)
    print("EXAMPLE 2: Batch Prediction from CSV")
    print("-" * 70)
    
    # Generate sample batch data
    sample_batch_path = DATA_DIR / 'sample_batch.csv'
    sample_data = generate_sample_data(n_samples=10, output_path=str(sample_batch_path),
                                       include_target=False)
    
    print(f"\nGenerating predictions for {len(sample_data)} applications...\n")
    
    batch_results = predict_batch_from_file(
        str(model_path), str(scaler_path), str(encoders_path),
        str(sample_batch_path),
        output_file=str(RESULTS_DIR / 'batch_predictions.csv')
    )
    
    print("\nBatch Prediction Results (first 5 rows):")
    print(batch_results[['default_prediction', 'default_probability', 'confidence']].head())
    
    print("\n" + "="*70)
    print("PREDICTION PIPELINE COMPLETED!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
