"""
Data preprocessing module for loan default prediction
Handles data loading, cleaning, encoding, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from config.config import *


class DataPreprocessor:
    """
    Class to handle all data preprocessing operations
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.categorical_features_original = CATEGORICAL_FEATURES.copy()
        
    def load_data(self, filepath):
        """
        Load data from CSV file
        
        Parameters:
        -----------
        filepath : str
            Path to the CSV file
            
        Returns:
        --------
        pd.DataFrame
            Loaded data
        """
        if not Path(filepath).exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        df = pd.read_csv(filepath)
        print(f"✓ Data loaded successfully. Shape: {df.shape}")
        return df
    
    def handle_missing_values(self, df):
        """
        Handle missing values using appropriate strategies
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
            
        Returns:
        --------
        pd.DataFrame
            Dataframe with missing values handled
        """
        print("\n--- Handling Missing Values ---")
        
        # Check for missing values
        missing_info = df.isnull().sum()
        if missing_info.sum() > 0:
            print(f"Missing values found:\n{missing_info[missing_info > 0]}")
            
            # Fill numerical features with median
            for col in NUMERICAL_FEATURES:
                if col in df.columns and df[col].isnull().sum() > 0:
                    median_val = df[col].median()
                    df[col].fillna(median_val, inplace=True)
                    print(f"  • {col}: filled with median ({median_val:.2f})")
            
            # Fill categorical features with mode
            for col in CATEGORICAL_FEATURES:
                if col in df.columns and df[col].isnull().sum() > 0:
                    mode_val = df[col].mode()[0]
                    df[col].fillna(mode_val, inplace=True)
                    print(f"  • {col}: filled with mode ({mode_val})")
        else:
            print("✓ No missing values found")
        
        return df
    
    def handle_outliers(self, df, method='iqr'):
        """
        Handle outliers using IQR or other methods
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        method : str
            Method to use ('iqr' or 'zscore')
            
        Returns:
        --------
        pd.DataFrame
            Dataframe with outliers handled
        """
        print("\n--- Handling Outliers ---")
        
        if method == 'iqr':
            for col in NUMERICAL_FEATURES:
                if col in df.columns and col != TARGET_COLUMN:
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    
                    outliers_count = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
                    if outliers_count > 0:
                        # Cap outliers instead of removing
                        df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
                        print(f"  • {col}: capped {outliers_count} outliers")
        
        print("✓ Outliers handled successfully")
        return df
    
    def encode_categorical_features(self, df, fit_encoders=True):
        """
        Encode categorical features using LabelEncoder
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        fit_encoders : bool
            If True, fit new encoders; if False, use existing ones
            
        Returns:
        --------
        pd.DataFrame
            Dataframe with encoded categorical features
        """
        print("\n--- Encoding Categorical Features ---")
        
        df_encoded = df.copy()
        
        for col in CATEGORICAL_FEATURES:
            if col in df_encoded.columns:
                if fit_encoders or col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df_encoded[col] = self.label_encoders[col].fit_transform(
                        df_encoded[col].astype(str)
                    )
                    print(f"  • {col}: encoded ({len(self.label_encoders[col].classes_)} classes)")
                else:
                    df_encoded[col] = self.label_encoders[col].transform(
                        df_encoded[col].astype(str)
                    )
                    print(f"  • {col}: transformed using fitted encoder")
        
        return df_encoded
    
    def remove_duplicates(self, df):
        """
        Remove duplicate rows
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
            
        Returns:
        --------
        pd.DataFrame
            Dataframe with duplicates removed
        """
        print("\n--- Removing Duplicates ---")
        
        duplicates_count = df.duplicated().sum()
        if duplicates_count > 0:
            df = df.drop_duplicates(keep='first')
            print(f"✓ Removed {duplicates_count} duplicate rows")
        else:
            print("✓ No duplicates found")
        
        return df
    
    def train_test_split_data(self, df, target_col=TARGET_COLUMN):
        """
        Split data into train and test sets
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        target_col : str
            Name of target column
            
        Returns:
        --------
        tuple
            (X_train, X_test, y_train, y_test)
        """
        print("\n--- Splitting Data ---")
        
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        self.feature_names = X.columns.tolist()
        
        if STRATIFY:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=TEST_SIZE,
                random_state=RANDOM_STATE,
                stratify=y
            )
            print("✓ Stratified split applied")
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=TEST_SIZE,
                random_state=RANDOM_STATE
            )
        
        print(f"  • Train set: {X_train.shape}")
        print(f"  • Test set: {X_test.shape}")
        print(f"  • Class distribution (train): {y_train.value_counts().to_dict()}")
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train, X_test, fit_scaler=True):
        """
        Scale numerical features using StandardScaler
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        X_test : pd.DataFrame
            Testing features
        fit_scaler : bool
            If True, fit scaler on training data
            
        Returns:
        --------
        tuple
            (X_train_scaled, X_test_scaled)
        """
        print("\n--- Scaling Features ---")
        
        if fit_scaler:
            self.scaler.fit(X_train)
            print("✓ Scaler fitted on training data")
        
        X_train_scaled = self.scaler.transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrame
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
        
        print("✓ Features scaled successfully")
        
        return X_train_scaled, X_test_scaled
    
    def apply_smote(self, X_train, y_train):
        """
        Apply SMOTE to handle class imbalance
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series
            Training target
            
        Returns:
        --------
        tuple
            (X_train_smote, y_train_smote)
        """
        if not USE_SMOTE:
            return X_train, y_train
        
        print("\n--- Applying SMOTE ---")
        
        from imblearn.over_sampling import SMOTE
        
        smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
        X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
        
        print(f"✓ SMOTE applied. New shape: {X_train_smote.shape}")
        print(f"  • New class distribution: {pd.Series(y_train_smote).value_counts().to_dict()}")
        
        return X_train_smote, y_train_smote
    
    def preprocess(self, filepath, target_col=TARGET_COLUMN):
        """
        Complete preprocessing pipeline
        
        Parameters:
        -----------
        filepath : str
            Path to the raw data CSV file
        target_col : str
            Name of target column
            
        Returns:
        --------
        dict
            Dictionary with processed data and transformers
        """
        print("=" * 50)
        print("STARTING DATA PREPROCESSING PIPELINE")
        print("=" * 50)
        
        # 1. Load data
        df = self.load_data(filepath)
        
        # 2. Remove duplicates
        df = self.remove_duplicates(df)
        
        # 3. Handle missing values
        df = self.handle_missing_values(df)
        
        # 4. Handle outliers
        df = self.handle_outliers(df)
        
        # 5. Encode categorical features
        df = self.encode_categorical_features(df, fit_encoders=True)
        
        # 6. Split data
        X_train, X_test, y_train, y_test = self.train_test_split_data(df, target_col)
        
        # 7. Scale features
        X_train, X_test = self.scale_features(X_train, X_test, fit_scaler=True)
        
        # 8. Apply SMOTE
        X_train, y_train = self.apply_smote(X_train, y_train)
        
        print("\n" + "=" * 50)
        print("PREPROCESSING COMPLETED SUCCESSFULLY")
        print("=" * 50 + "\n")
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names
        }
