# Intelligent Loan Default Prediction Engine

A comprehensive machine learning solution for predicting loan default risk and supporting better lending decisions.

## 📋 Project Overview

Financial institutions face significant losses when borrowers fail to repay their loans. This project develops an advanced machine learning model that analyzes comprehensive borrower data to accurately predict loan default risk. The system helps financial institutions:

- **Reduce Credit Risk**: Identify high-risk borrowers before approving loans
- **Optimize Lending Decisions**: Support data-driven lending policy decisions
- **Improve Portfolio Quality**: Reduce default rates and associated losses
- **Personalized Risk Assessment**: Tailor loan terms based on individual risk profiles

## 🎯 Key Features

### Multiple Machine Learning Models
- **XGBoost**: Gradient boosting with regularization
- **LightGBM**: Fast gradient boosting framework
- **CatBoost**: Handles categorical features natively

### Comprehensive Data Pipeline
- Automated data preprocessing and cleaning
- Intelligent missing value handling
- Outlier detection and treatment
- Categorical feature encoding
- Feature scaling with StandardScaler
- SMOTE for handling class imbalance

### Advanced Analytics
- Feature importance analysis
- Model comparison and evaluation
- ROC-AUC and Precision-Recall curves
- Confusion matrix analysis
- Comprehensive performance metrics

### Production-Ready Deployment
- Model serialization and persistence
- Batch prediction capabilities
- Single prediction interface
- Transformers (scaler, encoders) management

## 📁 Project Structure

```
Hacathon_DS_AI/
├── data/                          # Data directory
│   ├── loan_data.csv             # Raw dataset
│   ├── processed_loan_data.csv   # Processed dataset
│   └── sample_batch.csv          # Sample batch data
│
├── notebooks/                     # Jupyter notebooks
│   └── exploration.ipynb         # Data exploration
│
├── src/                          # Source code
│   ├── __init__.py
│   ├── data_preprocessor.py     # Data preprocessing module
│   ├── model_trainer.py         # Model training module
│   ├── prediction.py            # Prediction and inference
│   ├── visualization.py         # Visualization utilities
│   └── utils.py                 # Helper functions
│
├── config/                       # Configuration files
│   └── config.py                # Project configuration
│
├── models/                       # Trained models
│   ├── XGBoost_model.pkl
│   ├── LightGBM_model.pkl
│   ├── CatBoost_model.pkl
│   ├── scaler.pkl
│   └── label_encoders.pkl
│
├── results/                      # Output results
│   ├── model_results.csv
│   ├── feature_importance.csv
│   ├── training_report.txt
│   └── visualizations/
│
├── train.py                      # Main training script
├── predict.py                    # Prediction script
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or navigate to project directory
cd Hacathon_DS_AI

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Data

The project automatically generates sample data, but you can use your own:

```python
from src.utils import generate_sample_data

# Generate sample data
data = generate_sample_data(n_samples=5000, output_path='data/loan_data.csv')
```

### 3. Train Models

```bash
python train.py
```

This will:
- Load and preprocess data
- Train three ensemble models (XGBoost, LightGBM, CatBoost)
- Evaluate models on test set
- Generate visualizations
- Save best model and transformers

### 4. Make Predictions

```bash
python predict.py
```

Or use in your code:

```python
from src.prediction import LoanDefaultPredictor

predictor = LoanDefaultPredictor(
    model_path='models/XGBoost_model.pkl',
    scaler_path='models/scaler.pkl',
    encoders_path='models/label_encoders.pkl'
)

# Single prediction
result = predictor.predict({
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
})

print(f"Default Risk: {result['prediction'][0]}")
print(f"Probability: {result['probability'][0]:.2%}")
```

## 📊 Data Features

### Numerical Features
- **age**: Borrower age (18-80 years)
- **income**: Annual income
- **loan_amount**: Loan amount requested
- **loan_term**: Loan duration (months)
- **interest_rate**: Interest rate (%)
- **employment_years**: Years at current employment
- **credit_score**: Credit score (300-850)

### Categorical Features
- **marital_status**: Single, Married, Divorced, Widowed
- **education**: High School, Bachelor, Master, PhD
- **employment_type**: Salaried, Self-Employed, Freelance
- **home_ownership**: Own, Rent, Mortgage
- **has_credit_history**: Yes, No
- **loan_purpose**: Home, Auto, Education, Personal, Business

### Target Variable
- **default**: 0 (No Default), 1 (Default)

## 🤖 Model Performance

The models are evaluated using multiple metrics:

| Metric | Description |
|--------|-------------|
| **Accuracy** | Overall correctness of predictions |
| **Precision** | Ratio of correct positive predictions |
| **Recall** | Coverage of actual positive cases |
| **F1 Score** | Harmonic mean of precision and recall |
| **ROC AUC** | Area under ROC curve |
| **PR AUC** | Area under Precision-Recall curve |

## 🔧 Configuration

Edit `config/config.py` to customize:

```python
# Test-train split
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Feature lists
NUMERICAL_FEATURES = [...]
CATEGORICAL_FEATURES = [...]

# Model parameters
XGB_PARAMS = {...}
LIGHTGBM_PARAMS = {...}
CATBOOST_PARAMS = {...}

# Preprocessing options
USE_SMOTE = True  # Handle class imbalance
STRATIFY = True   # Stratified split
```

## 📈 Output Files

After training, the following files are generated:

### Models
- `models/XGBoost_model.pkl` - Best model
- `models/scaler.pkl` - Feature scaler
- `models/label_encoders.pkl` - Categorical encoders

### Results
- `results/model_results.csv` - Evaluation metrics
- `results/feature_importance.csv` - Feature rankings
- `results/training_report.txt` - Detailed report
- `results/visualizations/` - Charts and plots

## 🎨 Visualizations

The system generates:

- **Confusion Matrix**: Classification performance breakdown
- **ROC Curve**: Sensitivity vs specificity trade-off
- **Precision-Recall Curve**: For imbalanced classification
- **Feature Importance**: Top contributing features
- **Model Comparison**: Performance across models
- **Class Distribution**: Target variable distribution

## 🔍 Feature Importance

Top features influencing loan default predictions:

1. **Credit Score**: Strong predictor of repayment ability
2. **Loan-to-Income Ratio**: Risk exposure relative to income
3. **Employment Years**: Job stability indicator
4. **Income Level**: Financial capacity
5. **Interest Rate**: Risk premium applied
6. **Age**: Life experience and stability
7. **Loan Amount**: Absolute risk exposure
8. **Employment Type**: Income stability
9. **Loan Purpose**: Use case risk profile
10. **Education Level**: Earning potential

## 🚨 Use Cases

### 1. Loan Approval Decision
```python
predictor = LoanDefaultPredictor(...)
result = predictor.predict(loan_application)

if result['probability'][0] > 0.5:
    print("Application: APPROVED with conditions")
else:
    print("Application: HIGH RISK - Needs review")
```

### 2. Interest Rate Adjustment
```python
# Adjust rates based on default probability
base_rate = 5.0
default_prob = result['probability'][0]
adjusted_rate = base_rate + (default_prob * 10)  # 0-10% premium
```

### 3. Portfolio Risk Management
```python
# Batch analysis of loan portfolio
portfolio_results = predictor.predict_batch('portfolio.csv')
average_risk = portfolio_results['default_probability'].mean()
```

## 📈 Model Development Roadmap

- [x] Data preprocessing pipeline
- [x] Ensemble model training
- [x] Model evaluation and comparison
- [x] Feature importance analysis
- [x] Visualization dashboard
- [ ] Hyperparameter optimization (Bayesian)
- [ ] Deep learning models (LSTM, etc.)
- [ ] Model interpretability (SHAP)
- [ ] API deployment (Flask/FastAPI)
- [ ] Docker containerization
- [ ] CI/CD pipeline

## 🛠️ Dependencies

- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **scikit-learn**: ML algorithms and preprocessing
- **xgboost**: Extreme Gradient Boosting
- **lightgbm**: Light Gradient Boosting Machine
- **catboost**: Categorical Boosting
- **matplotlib/seaborn**: Visualization
- **imbalanced-learn**: SMOTE for class imbalance
- **joblib**: Model serialization

See `requirements.txt` for versions.

## 📝 Example Workflow

```python
from config.config import *
from src.data_preprocessor import DataPreprocessor
from src.model_trainer import ModelTrainer
from src.visualization import ModelVisualizer

# 1. Preprocess data
preprocessor = DataPreprocessor()
data = preprocessor.preprocess('data/loan_data.csv')

# 2. Train models
trainer = ModelTrainer()
trainer.train_all_models(
    data['X_train'], data['y_train'],
    data['X_test'], data['y_test']
)

# 3. Evaluate
results = trainer.evaluate_all_models(
    data['X_test'], data['y_test']
)

# 4. Visualize
visualizer = ModelVisualizer()
visualizer.create_report(results, trainer.get_feature_importance(...))
```

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

1. Feature engineering enhancements
2. Additional ensemble methods
3. Hyperparameter optimization
4. More evaluation metrics
5. Production deployment
6. API integration

## 📞 Support

For issues or questions:
1. Check existing documentation
2. Review code comments
3. Examine example scripts
4. Create an issue with details

## 📄 License

This project is provided as-is for educational and commercial use.

## 🙏 Acknowledgments

This project uses industry-standard machine learning techniques and best practices for financial modeling and risk assessment.

---

**Status**: ✅ Production Ready

**Last Updated**: 2026-04-14

**Version**: 1.0.0


**Author**:Hemanth Kumar S(https://github.com/kumarshemanth122-netizen)