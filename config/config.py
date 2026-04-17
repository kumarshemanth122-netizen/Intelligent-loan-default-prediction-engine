"""
Configuration settings for the Loan Default Prediction Engine
"""
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
CONFIG_DIR = PROJECT_ROOT / "config"

# Data files
RAW_DATA_PATH = DATA_DIR / "loan_data.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed_loan_data.csv"
TRAIN_DATA_PATH = DATA_DIR / "train_data.csv"
TEST_DATA_PATH = DATA_DIR / "test_data.csv"

# Model configuration
TEST_SIZE = 0.2
RANDOM_STATE = 42
TARGET_COLUMN = "default"
STRATIFY = True

# Feature engineering
NUMERICAL_FEATURES = [
    'age', 'income', 'loan_amount', 'loan_term', 
    'interest_rate', 'employment_years', 'credit_score'
]

CATEGORICAL_FEATURES = [
    'marital_status', 'education', 'employment_type', 
    'home_ownership', 'has_credit_history', 'loan_purpose'
]

# Imbalance handling
USE_SMOTE = True
RANDOM_UNDER_SAMPLE = False

# Model hyperparameters
XGB_PARAMS = {
    'n_estimators': 100,
    'max_depth': 6,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': RANDOM_STATE,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'scale_pos_weight': 3,
}

LIGHTGBM_PARAMS = {
    'n_estimators': 100,
    'max_depth': 6,
    'learning_rate': 0.1,
    'num_leaves': 31,
    'random_state': RANDOM_STATE,
}

CATBOOST_PARAMS = {
    'iterations': 100,
    'depth': 6,
    'learning_rate': 0.1,
    'random_state': RANDOM_STATE,
    'verbose': 0,
}

# Evaluation metrics
EVALUATION_METRICS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc']

# Output settings
SAVE_MODELS = True
SAVE_RESULTS = True
VERBOSE = True
