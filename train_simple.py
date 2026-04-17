"""
Simplified Training Script for Loan Default Prediction Engine
Works with latest versions of ML libraries
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
import joblib
import warnings

warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))
from config.config import *
from src.utils import generate_sample_data

print("\n" + "="*80)
print("LOAN DEFAULT PREDICTION ENGINE - SIMPLIFIED TRAINING")
print("="*80 + "\n")

# Step 1: Prepare Data
print("Step 1: Loading Data...")
if not Path(DATA_DIR / 'loan_data.csv').exists():
    print("  Generating sample dataset...")
    df = generate_sample_data(n_samples=5000, output_path=str(DATA_DIR / 'loan_data.csv'), include_target=True)
else:
    print("  Loading existing data...")
    df = pd.read_csv(DATA_DIR / 'loan_data.csv')

print(f"  ✓ Data shape: {df.shape}")
print(f"  Default distribution: {df['default'].value_counts().to_dict()}")

# Step 2: Preprocessing
print("\nStep 2: Preprocessing Data...")
df_processed = df.copy()

# Encode categorical features
label_encoders = {}
for col in CATEGORICAL_FEATURES:
    if col in df_processed.columns:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col].astype(str))
        label_encoders[col] = le

# Prepare features
X = df_processed.drop(columns=[TARGET_COLUMN])
y = df_processed[TARGET_COLUMN]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"  ✓ Train set: {X_train_scaled.shape}")
print(f"  ✓ Test set: {X_test_scaled.shape}")

# Handle SMOTE for training
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
print(f"  ✓ After SMOTE: {X_train_balanced.shape}")

# Step 3: Train Models
print("\nStep 3: Training Models...")
models = {}
results = {}

# Model 1: Logistic Regression
print("  [1/5] Logistic Regression...")
lr = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
lr.fit(X_train_balanced, y_train_balanced)
models['Logistic Regression'] = lr
y_pred = lr.predict(X_test_scaled)
y_pred_proba = lr.predict_proba(X_test_scaled)[:, 1]
results['Logistic Regression'] = {
    'accuracy': accuracy_score(y_test, y_pred),
    'precision': precision_score(y_test, y_pred, zero_division=0),
    'recall': recall_score(y_test, y_pred, zero_division=0),
    'f1': f1_score(y_test, y_pred, zero_division=0),
    'roc_auc': roc_auc_score(y_test, y_pred_proba)
}

# Model 2: Random Forest
print("  [2/5] Random Forest...")
rf = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train_balanced, y_train_balanced)
models['Random Forest'] = rf
y_pred = rf.predict(X_test_scaled)
y_pred_proba = rf.predict_proba(X_test_scaled)[:, 1]
results['Random Forest'] = {
    'accuracy': accuracy_score(y_test, y_pred),
    'precision': precision_score(y_test, y_pred, zero_division=0),
    'recall': recall_score(y_test, y_pred, zero_division=0),
    'f1': f1_score(y_test, y_pred, zero_division=0),
    'roc_auc': roc_auc_score(y_test, y_pred_proba)
}

# Model 3: Gradient Boosting
print("  [3/5] Gradient Boosting...")
gb = GradientBoostingClassifier(n_estimators=100, max_depth=7, learning_rate=0.1, random_state=RANDOM_STATE)
gb.fit(X_train_balanced, y_train_balanced)
models['Gradient Boosting'] = gb
y_pred = gb.predict(X_test_scaled)
y_pred_proba = gb.predict_proba(X_test_scaled)[:, 1]
results['Gradient Boosting'] = {
    'accuracy': accuracy_score(y_test, y_pred),
    'precision': precision_score(y_test, y_pred, zero_division=0),
    'recall': recall_score(y_test, y_pred, zero_division=0),
    'f1': f1_score(y_test, y_pred, zero_division=0),
    'roc_auc': roc_auc_score(y_test, y_pred_proba)
}

# Model 4: XGBoost
print("  [4/5] XGBoost...")
xgb_model = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, 
                             subsample=0.8, random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
xgb_model.fit(X_train_balanced, y_train_balanced)
models['XGBoost'] = xgb_model
y_pred = xgb_model.predict(X_test_scaled)
y_pred_proba = xgb_model.predict_proba(X_test_scaled)[:, 1]
results['XGBoost'] = {
    'accuracy': accuracy_score(y_test, y_pred),
    'precision': precision_score(y_test, y_pred, zero_division=0),
    'recall': recall_score(y_test, y_pred, zero_division=0),
    'f1': f1_score(y_test, y_pred, zero_division=0),
    'roc_auc': roc_auc_score(y_test, y_pred_proba),
    'y_pred': y_pred,
    'y_pred_proba': y_pred_proba
}

# Model 5: LightGBM
print("  [5/5] LightGBM...")
lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=7, learning_rate=0.1, 
                              random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1)
lgb_model.fit(X_train_balanced, y_train_balanced)
models['LightGBM'] = lgb_model
y_pred = lgb_model.predict(X_test_scaled)
y_pred_proba = lgb_model.predict_proba(X_test_scaled)[:, 1]
results['LightGBM'] = {
    'accuracy': accuracy_score(y_test, y_pred),
    'precision': precision_score(y_test, y_pred, zero_division=0),
    'recall': recall_score(y_test, y_pred, zero_division=0),
    'f1': f1_score(y_test, y_pred, zero_division=0),
    'roc_auc': roc_auc_score(y_test, y_pred_proba)
}

# Step 4: Display Results
print("\n" + "="*80)
print("MODEL EVALUATION RESULTS")
print("="*80)

results_df = pd.DataFrame(results).T
print("\n" + results_df.to_string())

# Find best model
best_model_name = results_df['f1'].idxmax()
print(f"\n{'='*80}")
print(f"BEST MODEL: {best_model_name}")
print(f"{'='*80}")
for metric, value in results[best_model_name].items():
    if metric not in ['y_pred', 'y_pred_proba']:
        print(f"  • {metric.upper()}: {value:.4f}")

# Step 5: Save Models
print(f"\nStep 4: Saving Models...")
Path(MODELS_DIR).mkdir(exist_ok=True)

# Save best model
best_model = models[best_model_name]
joblib.dump(best_model, MODELS_DIR / f'{best_model_name}_model.pkl')
print(f"  ✓ Best model saved: {MODELS_DIR / f'{best_model_name}_model.pkl'}")

# Save scaler
joblib.dump(scaler, MODELS_DIR / 'scaler.pkl')
print(f"  ✓ Scaler saved: {MODELS_DIR / 'scaler.pkl'}")

# Save encoders
joblib.dump(label_encoders, MODELS_DIR / 'label_encoders.pkl')
print(f"  ✓ Encoders saved: {MODELS_DIR / 'label_encoders.pkl'}")

# Save results
Path(RESULTS_DIR).mkdir(exist_ok=True)
results_df.to_csv(RESULTS_DIR / 'model_results.csv')
print(f"  ✓ Results saved: {RESULTS_DIR / 'model_results.csv'}")

print("\n" + "="*80)
print("TRAINING COMPLETED SUCCESSFULLY!")
print("="*80)
print(f"\n✓ All models trained and saved")
print(f"✓ Best model: {best_model_name}")
print(f"✓ Models location: {MODELS_DIR}")
print(f"✓ Results location: {RESULTS_DIR}")

print("\nNext steps:")
print("  1. Run predictions: python predict.py")
print("  2. Start API: python app.py")
print("  3. Explore notebook: jupyter notebook notebooks/exploration.ipynb")
print("\n" + "="*80 + "\n")
