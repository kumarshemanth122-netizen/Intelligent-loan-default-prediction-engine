"""
Visualization module for model analysis and insights
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config.config import *


class ModelVisualizer:
    """
    Class to create visualizations for model analysis
    """
    
    def __init__(self, figsize=(12, 6)):
        self.figsize = figsize
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = figsize
    
    def plot_confusion_matrix(self, y_test, y_pred, model_name, save_path=None):
        """
        Plot confusion matrix
        """
        cm = confusion_matrix(y_test, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['No Default', 'Default'],
                   yticklabels=['No Default', 'Default'])
        
        ax.set_title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        ax.set_ylabel('Actual', fontsize=12)
        ax.set_xlabel('Predicted', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.show()
        return fig
    
    def plot_roc_curve(self, y_test, y_pred_proba, model_name, save_path=None):
        """
        Plot ROC curve
        """
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(f'ROC Curve - {model_name}', fontsize=14, fontweight='bold')
        ax.legend(loc="lower right", fontsize=11)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.show()
        return fig
    
    def plot_precision_recall_curve(self, y_test, y_pred_proba, model_name, save_path=None):
        """
        Plot Precision-Recall curve
        """
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        pr_auc = auc(recall, precision)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall, precision, color='darkgreen', lw=2, 
               label=f'PR curve (AUC = {pr_auc:.4f})')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title(f'Precision-Recall Curve - {model_name}', fontsize=14, fontweight='bold')
        ax.legend(loc="lower left", fontsize=11)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.show()
        return fig
    
    def plot_feature_importance(self, feature_importance_df, model_name, top_n=15, save_path=None):
        """
        Plot feature importance
        """
        top_features = feature_importance_df.head(top_n)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        bars = ax.barh(range(len(top_features)), top_features['importance'].values, color='steelblue')
        
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features['feature'].values)
        ax.set_xlabel('Importance Score', fontsize=12)
        ax.set_title(f'Top {top_n} Feature Importance - {model_name}', 
                    fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        
        # Add value labels on bars
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2, f'{width:.4f}',
                   ha='left', va='center', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.show()
        return fig
    
    def plot_model_comparison(self, results_summary, metric='f1', save_path=None):
        """
        Compare multiple models
        
        Parameters:
        -----------
        results_summary : pd.DataFrame
            Summary of model results
        metric : str
            Metric to compare models on
        save_path : str
            Path to save figure
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC', 'PR AUC']
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            colors = ['green' if val == results_summary[metric].max() else 'steelblue' 
                     for val in results_summary[metric]]
            
            ax.bar(results_summary['Model'], results_summary[metric], color=colors)
            ax.set_ylabel(metric, fontsize=11)
            ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
            ax.set_ylim([0, 1])
            ax.tick_params(axis='x', rotation=45)
            
            # Add value labels
            for i, v in enumerate(results_summary[metric]):
                ax.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.show()
        return fig
    
    def plot_class_distribution(self, y, title='Class Distribution', save_path=None):
        """
        Plot class distribution
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        
        counts = y.value_counts()
        labels = ['No Default', 'Default']
        colors = ['#2ecc71', '#e74c3c']
        
        bars = ax.bar(labels, [counts[0], counts[1]], color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}\n({height/len(y)*100:.1f}%)',
                   ha='center', va='bottom', fontsize=11)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.show()
        return fig
    
    def create_report(self, results, feature_importance_df, y_test, 
                     output_dir=RESULTS_DIR):
        """
        Create comprehensive visualization report
        
        Parameters:
        -----------
        results : dict
            Model evaluation results
        feature_importance_df : pd.DataFrame
            Feature importance dataframe
        y_test : pd.Series
            Test labels
        output_dir : str
            Directory to save visualizations
        """
        print("\n" + "="*50)
        print("GENERATING VISUALIZATIONS")
        print("="*50)
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        for model_name, metrics in results.items():
            model_dir = Path(output_dir) / model_name
            model_dir.mkdir(parents=True, exist_ok=True)
            
            # Confusion Matrix
            self.plot_confusion_matrix(
                y_test, metrics['y_pred'], model_name,
                save_path=str(model_dir / 'confusion_matrix.png')
            )
            
            # ROC Curve
            self.plot_roc_curve(
                y_test, metrics['y_pred_proba'], model_name,
                save_path=str(model_dir / 'roc_curve.png')
            )
            
            # Precision-Recall Curve
            self.plot_precision_recall_curve(
                y_test, metrics['y_pred_proba'], model_name,
                save_path=str(model_dir / 'pr_curve.png')
            )
        
        # Feature Importance
        best_model_name = list(results.keys())[0]
        self.plot_feature_importance(
            feature_importance_df, best_model_name,
            save_path=str(Path(output_dir) / 'feature_importance.png')
        )
        
        # Class Distribution
        self.plot_class_distribution(
            y_test, 'Test Set Class Distribution',
            save_path=str(Path(output_dir) / 'class_distribution.png')
        )
        
        print(f"✓ All visualizations saved to {output_dir}")
