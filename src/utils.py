"""
Utility functions for the loan default prediction project
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json
from datetime import datetime
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config.config import *


def save_results_to_csv(results, output_path=None):
    """
    Save model evaluation results to CSV
    
    Parameters:
    -----------
    results : dict
        Model evaluation results
    output_path : str
        Path to save results
    """
    if output_path is None:
        output_path = RESULTS_DIR / 'model_comparison.csv'
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    summary_data = []
    for model_name, metrics in results.items():
        summary_data.append({
            'Model': model_name,
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1 Score': metrics['f1'],
            'ROC AUC': metrics['roc_auc'],
            'PR AUC': metrics['pr_auc']
        })
    
    df = pd.DataFrame(summary_data)
    df.to_csv(output_path, index=False)
    print(f"✓ Results saved to {output_path}")
    
    return df


def save_transformers(scaler, label_encoders, output_dir=MODELS_DIR):
    """
    Save scaler and label encoders
    
    Parameters:
    -----------
    scaler : StandardScaler
        Fitted scaler
    label_encoders : dict
        Fitted label encoders
    output_dir : str
        Directory to save transformers
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save scaler
    scaler_path = Path(output_dir) / 'scaler.pkl'
    joblib.dump(scaler, scaler_path)
    print(f"✓ Scaler saved to {scaler_path}")
    
    # Save encoders
    encoders_path = Path(output_dir) / 'label_encoders.pkl'
    joblib.dump(label_encoders, encoders_path)
    print(f"✓ Label encoders saved to {encoders_path}")
    
    return scaler_path, encoders_path


def generate_sample_data(n_samples=1000, output_path=None, include_target=True):
    """
    Generate sample loan data for testing
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    output_path : str
        Path to save generated data
    include_target : bool
        Whether to include target variable
    
    Returns:
    --------
    pd.DataFrame
        Generated data
    """
    np.random.seed(RANDOM_STATE)
    
    data = {
        'age': np.random.randint(18, 80, n_samples),
        'income': np.random.randint(20000, 200000, n_samples),
        'loan_amount': np.random.randint(5000, 500000, n_samples),
        'loan_term': np.random.choice([12, 24, 36, 48, 60], n_samples),
        'interest_rate': np.random.uniform(2, 15, n_samples),
        'employment_years': np.random.randint(0, 50, n_samples),
        'credit_score': np.random.randint(300, 850, n_samples),
        'marital_status': np.random.choice(['Single', 'Married', 'Divorced', 'Widowed'], n_samples),
        'education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n_samples),
        'employment_type': np.random.choice(['Salaried', 'Self-Employed', 'Freelance'], n_samples),
        'home_ownership': np.random.choice(['Own', 'Rent', 'Mortgage'], n_samples),
        'has_credit_history': np.random.choice(['Yes', 'No'], n_samples),
        'loan_purpose': np.random.choice(['Home', 'Auto', 'Education', 'Personal', 'Business'], n_samples),
    }
    
    df = pd.DataFrame(data)
    
    if include_target:
        # Generate target with some correlation to features
        default_prob = (
            0.3 * (df['credit_score'] < 600) +
            0.2 * (df['income'] < 30000) +
            0.2 * (df['loan_amount'] / df['income'] > 5) +
            0.1 * (df['employment_years'] < 2) +
            0.05
        )
        default_prob = np.clip(default_prob, 0, 1)
        df['default'] = (np.random.random(n_samples) < default_prob).astype(int)
    
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"✓ Generated {n_samples} samples and saved to {output_path}")
    
    return df


def print_data_info(df):
    """
    Print information about the dataset
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    """
    print("\n" + "="*60)
    print("DATASET INFORMATION")
    print("="*60)
    
    print(f"\nShape: {df.shape}")
    print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    print("\nData Types:")
    print(df.dtypes)
    
    print("\nMissing Values:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("None")
    
    print("\nBasic Statistics:")
    print(df.describe())
    
    if 'default' in df.columns:
        print("\nTarget Variable Distribution:")
        print(df['default'].value_counts())
        print(df['default'].value_counts(normalize=True))


def create_training_report(results, feature_importance_df, preprocessing_info, output_path=None):
    """
    Create a comprehensive training report
    
    Parameters:
    -----------
    results : dict
        Model evaluation results
    feature_importance_df : pd.DataFrame
        Feature importance dataframe
    preprocessing_info : dict
        Information about preprocessing
    output_path : str
        Path to save report
    """
    if output_path is None:
        output_path = RESULTS_DIR / 'training_report.txt'
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    report = []
    report.append("=" * 70)
    report.append("LOAN DEFAULT PREDICTION ENGINE - TRAINING REPORT")
    report.append("=" * 70)
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    report.append("\n\n--- PREPROCESSING INFORMATION ---")
    for key, value in preprocessing_info.items():
        if key not in ['X_train', 'X_test', 'y_train', 'y_test']:
            report.append(f"{key}: {value}")
    
    report.append("\n\n--- MODEL PERFORMANCE ---")
    for model_name, metrics in results.items():
        report.append(f"\n{model_name}:")
        report.append(f"  Accuracy:  {metrics['accuracy']:.4f}")
        report.append(f"  Precision: {metrics['precision']:.4f}")
        report.append(f"  Recall:    {metrics['recall']:.4f}")
        report.append(f"  F1 Score:  {metrics['f1']:.4f}")
        report.append(f"  ROC AUC:   {metrics['roc_auc']:.4f}")
        report.append(f"  PR AUC:    {metrics['pr_auc']:.4f}")
    
    report.append("\n\n--- TOP 10 IMPORTANT FEATURES ---")
    for idx, (feat, imp) in enumerate(feature_importance_df.head(10).values, 1):
        report.append(f"{idx:2d}. {feat:25s}: {imp:.6f}")
    
    report.append("\n" + "=" * 70 + "\n")
    
    report_text = "\n".join(report)
    
    with open(output_path, 'w') as f:
        f.write(report_text)
    
    print(f"✓ Training report saved to {output_path}")
    
    return report_text


def export_sample_predictions(predictor, n_samples=5, output_path=None):
    """
    Generate and export sample predictions
    
    Parameters:
    -----------
    predictor : LoanDefaultPredictor
        Fitted predictor
    n_samples : int
        Number of samples to generate
    output_path : str
        Path to save predictions
    """
    from src.utils import generate_sample_data
    
    # Generate sample data without target
    sample_data = generate_sample_data(n_samples=n_samples, include_target=False)
    
    # Get predictions
    predictions = predictor.predict(sample_data)
    
    # Create results dataframe
    results_df = sample_data.copy()
    results_df['default_prediction'] = predictions['prediction']
    results_df['default_probability'] = predictions['probability']
    results_df['confidence'] = predictions['confidence']
    
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(output_path, index=False)
        print(f"✓ Sample predictions saved to {output_path}")
    
    return results_df
