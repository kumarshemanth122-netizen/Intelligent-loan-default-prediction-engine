"""
Model training module for loan default prediction
Trains and evaluates multiple machine learning models
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc, confusion_matrix,
    classification_report, precision_recall_curve
)
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import joblib
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config.config import *


class ModelTrainer:
    """
    Class to train and evaluate multiple machine learning models
    """
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
    def train_xgboost(self, X_train, y_train, X_val, y_val):
        """
        Train XGBoost model
        """
        print("\n--- Training XGBoost ---")
        
        model = xgb.XGBClassifier(**XGB_PARAMS)
        
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=0
        )
        
        self.models['XGBoost'] = model
        print("✓ XGBoost model trained successfully")
        
        return model
    
    def train_lightgbm(self, X_train, y_train, X_val, y_val):
        """
        Train LightGBM model
        """
        print("\n--- Training LightGBM ---")
        
        model = lgb.LGBMClassifier(**LIGHTGBM_PARAMS)
        
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)]
        )
        
        self.models['LightGBM'] = model
        print("✓ LightGBM model trained successfully")
        
        return model
    
    def train_catboost(self, X_train, y_train, X_val, y_val):
        """
        Train CatBoost model
        """
        print("\n--- Training CatBoost ---")
        
        model = CatBoostClassifier(**CATBOOST_PARAMS)
        
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=0
        )
        
        self.models['CatBoost'] = model
        print("✓ CatBoost model trained successfully")
        
        return model
    
    def train_all_models(self, X_train, y_train, X_test, y_test, validation_split=0.2):
        """
        Train all ensemble models
        
        Parameters:
        -----------
        X_train, y_train : Training data
        X_test, y_test : Test data
        validation_split : float
            Fraction of training data to use for validation
        """
        print("\n" + "=" * 50)
        print("TRAINING ENSEMBLE MODELS")
        print("=" * 50)
        
        # Split training data for validation
        from sklearn.model_selection import train_test_split
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train,
            test_size=validation_split,
            random_state=RANDOM_STATE,
            stratify=y_train
        )
        
        print(f"\nValidation split: {validation_split}")
        print(f"Training samples: {X_tr.shape[0]}, Validation samples: {X_val.shape[0]}")
        
        # Train models
        self.train_xgboost(X_tr, y_tr, X_val, y_val)
        self.train_lightgbm(X_tr, y_tr, X_val, y_val)
        self.train_catboost(X_tr, y_tr, X_val, y_val)
        
        return self.models
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """
        Evaluate a single model
        
        Parameters:
        -----------
        model : sklearn estimator
            Trained model
        X_test : pd.DataFrame
            Test features
        y_test : pd.Series
            Test target
        model_name : str
            Name of the model
            
        Returns:
        --------
        dict
            Dictionary with evaluation metrics
        """
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'model_name': model_name,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        # Precision-Recall AUC
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        metrics['pr_auc'] = auc(recall, precision)
        
        return metrics
    
    def evaluate_all_models(self, X_test, y_test):
        """
        Evaluate all trained models
        
        Parameters:
        -----------
        X_test : pd.DataFrame
            Test features
        y_test : pd.Series
            Test target
        """
        print("\n" + "=" * 50)
        print("EVALUATING MODELS ON TEST SET")
        print("=" * 50)
        
        for model_name, model in self.models.items():
            metrics = self.evaluate_model(model, X_test, y_test, model_name)
            self.results[model_name] = metrics
            
            print(f"\n{model_name} Performance:")
            print(f"  • Accuracy:  {metrics['accuracy']:.4f}")
            print(f"  • Precision: {metrics['precision']:.4f}")
            print(f"  • Recall:    {metrics['recall']:.4f}")
            print(f"  • F1 Score:  {metrics['f1']:.4f}")
            print(f"  • ROC AUC:   {metrics['roc_auc']:.4f}")
            print(f"  • PR AUC:    {metrics['pr_auc']:.4f}")
        
        # Find best model
        self.best_model_name = max(
            self.results.keys(),
            key=lambda x: self.results[x]['f1']
        )
        self.best_model = self.models[self.best_model_name]
        
        print(f"\n{'='*50}")
        print(f"BEST MODEL: {self.best_model_name}")
        print(f"{'='*50}\n")
        
        return self.results
    
    def get_feature_importance(self, feature_names):
        """
        Get feature importance from the best model
        
        Parameters:
        -----------
        feature_names : list
            List of feature names
            
        Returns:
        --------
        pd.DataFrame
            Feature importance dataframe
        """
        if self.best_model is None:
            raise ValueError("No model has been trained yet")
        
        print(f"\n--- Feature Importance ({self.best_model_name}) ---")
        
        if self.best_model_name in ['XGBoost', 'LightGBM']:
            importances = self.best_model.feature_importances_
        else:  # CatBoost
            importances = self.best_model.feature_importances_
        
        # Create dataframe
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Most Important Features:")
        for idx, (feat, imp) in enumerate(feature_importance_df.head(10).values, 1):
            print(f"  {idx}. {feat}: {imp:.4f}")
        
        return feature_importance_df
    
    def save_best_model(self, filepath):
        """
        Save the best trained model
        
        Parameters:
        -----------
        filepath : str
            Path to save the model
        """
        if self.best_model is None:
            raise ValueError("No model to save")
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.best_model, filepath)
        print(f"✓ Best model ({self.best_model_name}) saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load a saved model
        
        Parameters:
        -----------
        filepath : str
            Path to the saved model
            
        Returns:
        --------
        sklearn estimator
            Loaded model
        """
        model = joblib.load(filepath)
        print(f"✓ Model loaded from {filepath}")
        return model
    
    def get_summary(self):
        """
        Get summary of all model results
        
        Returns:
        --------
        pd.DataFrame
            Summary dataframe
        """
        summary_data = []
        for model_name, metrics in self.results.items():
            summary_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1 Score': metrics['f1'],
                'ROC AUC': metrics['roc_auc'],
                'PR AUC': metrics['pr_auc']
            })
        
        summary_df = pd.DataFrame(summary_data)
        return summary_df
