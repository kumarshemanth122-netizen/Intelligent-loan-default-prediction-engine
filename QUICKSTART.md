# Quick Start Guide for Intelligent Loan Default Prediction Engine

## Installation (5 minutes)

```bash
# 1. Navigate to project directory
cd Hacathon_DS_AI

# 2. Create virtual environment
python -m venv venv

# 3. Activate environment (Windows)
venv\Scripts\activate

# 4. Install dependencies
pip install -r requirements.txt
```

## Training Model (10 minutes)

```bash
# Run the main training script
python train.py
```

This will:
- Generate or load sample data (5,000 borrowers)
- Preprocess and clean the data
- Train 5 different machine learning models
- Evaluate and compare models
- Save the best model and transformers
- Generate performance reports and visualizations

## Making Predictions (2 minutes)

### Option 1: Run prediction script
```bash
python predict.py
```

### Option 2: Use in your code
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

print(f"Risk: {result['prediction'][0]}")
print(f"Probability: {result['probability'][0]:.2%}")
```

## Using Jupyter Notebook

```bash
# Open the interactive notebook
jupyter notebook notebooks/exploration.ipynb
```

This notebook includes:
- Data exploration and analysis
- Model training and evaluation
- Feature importance analysis
- Prediction examples
- Model deployment code

## Project Structure

```
📁 Hacathon_DS_AI/
  ├── 📁 data/              # Data files
  ├── 📁 models/            # Trained models
  ├── 📁 results/           # Results and visualizations
  ├── 📁 src/               # Source code
  ├── 📁 config/            # Configuration
  ├── 📁 notebooks/         # Jupyter notebooks
  ├── train.py              # Training script
  ├── predict.py            # Prediction script
  ├── requirements.txt      # Dependencies
  └── README.md             # Full documentation
```

## Key Files

| File | Purpose |
|------|---------|
| `train.py` | Main training pipeline |
| `predict.py` | Make predictions |
| `src/data_preprocessor.py` | Data cleaning and preprocessing |
| `src/model_trainer.py` | Model training and evaluation |
| `src/prediction.py` | Prediction interface |
| `config/config.py` | Configuration settings |

## Customization

Edit `config/config.py` to modify:

```python
# Test-train split
TEST_SIZE = 0.2

# Model hyperparameters
XGB_PARAMS = {...}

# Feature lists
NUMERICAL_FEATURES = [...]
CATEGORICAL_FEATURES = [...]

# Enable/disable features
USE_SMOTE = True
SAVE_MODELS = True
```

## Expected Output

After running `python train.py`, you'll see:

```
✓ Data loaded successfully. Shape: (5000, 14)
✓ Duplicates removed: 0 rows
--- Encoding Categorical Features ---
--- Training Ensemble Models ---
--- Evaluating Models on Test Set ---

XGBoost Performance:
  • Accuracy:  0.8547
  • Precision: 0.7823
  • Recall:    0.6891
  • F1 Score:  0.7326
  • ROC AUC:   0.9123

✓ Best model: XGBoost
✓ Models saved to: models/
✓ Results saved to: results/
```

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'xgboost'"
**Solution**: Run `pip install -r requirements.txt`

### Issue: "No such file or directory: 'data/loan_data.csv'"
**Solution**: The script will auto-generate sample data on first run

### Issue: "CUDA not found" warning
**Solution**: This is normal if you don't have GPU. Models will use CPU.

## Performance Tips

1. **Faster training**: Reduce dataset size in `config.py`
2. **Better models**: Increase `n_estimators` in hyperparameter tuning
3. **More features**: Add new features in feature engineering section
4. **Better preprocessing**: Adjust outlier thresholds in `DataPreprocessor`

## Support

For questions or issues:
1. Check README.md for detailed documentation
2. Review example code in `notebooks/exploration.ipynb`
3. Check config/config.py for available settings
4. Examine docstrings in source files (src/)

## Next Steps

After training and verifying the model:

1. **Deploy to API**: Use Flask or FastAPI
2. **Monitor Performance**: Track predictions over time
3. **Retrain Regularly**: Schedule weekly/monthly retraining
4. **Integrate with System**: Connect to lending platform
5. **Set Thresholds**: Define decision rules based on probability

---

**Time to Production**: ~30 minutes with this guide!

Good luck with your loan default prediction system! 🚀
