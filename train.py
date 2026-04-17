"""
Main training script for the Loan Default Prediction Engine
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from config.config import *
from src.data_preprocessor import DataPreprocessor
from src.model_trainer import ModelTrainer
from src.visualization import ModelVisualizer
from src.utils import (
    save_results_to_csv, save_transformers, generate_sample_data,
    print_data_info, create_training_report
)


def main():
    """
    Main training pipeline
    """
    print("\n" + "="*70)
    print("LOAN DEFAULT PREDICTION ENGINE - TRAINING PIPELINE")
    print("="*70 + "\n")
    
    # Step 1: Generate or load data
    print("Step 1: Preparing Data")
    print("-" * 70)
    
    if not RAW_DATA_PATH.exists():
        print("Generating sample dataset...")
        raw_data = generate_sample_data(
            n_samples=5000,
            output_path=str(RAW_DATA_PATH),
            include_target=True
        )
    else:
        print(f"Loading data from {RAW_DATA_PATH}...")
        raw_data = pd.read_csv(RAW_DATA_PATH)
    
    print_data_info(raw_data)
    
    # Step 2: Preprocessing
    print("\n\nStep 2: Data Preprocessing")
    print("-" * 70)
    
    preprocessor = DataPreprocessor()
    preprocessed_data = preprocessor.preprocess(str(RAW_DATA_PATH))
    
    X_train = preprocessed_data['X_train']
    X_test = preprocessed_data['X_test']
    y_train = preprocessed_data['y_train']
    y_test = preprocessed_data['y_test']
    
    # Step 3: Model Training
    print("\n\nStep 3: Model Training")
    print("-" * 70)
    
    trainer = ModelTrainer()
    trainer.train_all_models(X_train, y_train, X_test, y_test, validation_split=0.2)
    
    # Step 4: Model Evaluation
    print("\n\nStep 4: Model Evaluation")
    print("-" * 70)
    
    results = trainer.evaluate_all_models(X_test, y_test)
    
    # Step 5: Feature Importance
    print("\n\nStep 5: Feature Importance Analysis")
    print("-" * 70)
    
    feature_importance = trainer.get_feature_importance(preprocessed_data['feature_names'])
    
    # Step 6: Visualizations
    print("\n\nStep 6: Creating Visualizations")
    print("-" * 70)
    
    visualizer = ModelVisualizer()
    summary_df = trainer.get_summary()
    print("\nModel Comparison Summary:")
    print(summary_df.to_string(index=False))
    
    visualizer.create_report(results, feature_importance, y_test, output_dir=str(RESULTS_DIR))
    visualizer.plot_model_comparison(summary_df, save_path=str(RESULTS_DIR / 'model_comparison.png'))
    
    # Step 7: Save Models and Transformers
    print("\n\nStep 7: Saving Models and Transformers")
    print("-" * 70)
    
    if SAVE_MODELS:
        best_model_path = MODELS_DIR / f'{trainer.best_model_name}_model.pkl'
        trainer.save_best_model(str(best_model_path))
        
        scaler_path, encoders_path = save_transformers(
            preprocessor.scaler,
            preprocessor.label_encoders,
            output_dir=str(MODELS_DIR)
        )
    
    # Step 8: Save Results
    print("\n\nStep 8: Saving Results")
    print("-" * 70)
    
    if SAVE_RESULTS:
        results_df = save_results_to_csv(results, output_path=str(RESULTS_DIR / 'model_results.csv'))
        feature_importance.to_csv(str(RESULTS_DIR / 'feature_importance.csv'), index=False)
        
        # Create comprehensive report
        preprocessing_info = {
            'Train shape': X_train.shape,
            'Test shape': X_test.shape,
            'Training samples': len(y_train),
            'Testing samples': len(y_test),
        }
        
        create_training_report(results, feature_importance, preprocessing_info,
                             output_path=str(RESULTS_DIR / 'training_report.txt'))
    
    # Step 9: Summary
    print("\n\n" + "="*70)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"\nBest Model: {trainer.best_model_name}")
    print(f"F1 Score: {trainer.results[trainer.best_model_name]['f1']:.4f}")
    print(f"ROC AUC: {trainer.results[trainer.best_model_name]['roc_auc']:.4f}")
    
    print(f"\n📁 Models saved to: {MODELS_DIR}")
    print(f"📊 Results saved to: {RESULTS_DIR}")
    print(f"📈 Visualizations saved to: {RESULTS_DIR}")
    
    print("\n" + "="*70 + "\n")
    
    return trainer, preprocessor, results, feature_importance


if __name__ == "__main__":
    import pandas as pd
    
    trainer, preprocessor, results, feature_importance = main()
