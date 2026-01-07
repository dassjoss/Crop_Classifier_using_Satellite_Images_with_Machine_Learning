"""
Model evaluation and metrics calculation.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    classification_report, 
    balanced_accuracy_score,
    confusion_matrix,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)
from typing import Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """
    Evaluates trained models and generates performance metrics.
    """
    
    def __init__(self):
        """Initialize the evaluator."""
        self.metrics = {}
    
    def evaluate(self, y_true: pd.Series, y_pred: np.ndarray,
                verbose: bool = True) -> Dict[str, Any]:
        """
        Evaluate model predictions with comprehensive metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            verbose: Whether to print results
            
        Returns:
            Dictionary with evaluation metrics
        """
        if verbose:
            print("\n📊 MODEL EVALUATION")
            print("="*70)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
            'f1_macro': f1_score(y_true, y_pred, average='macro'),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        self.metrics = metrics
        
        if verbose:
            print(f"Accuracy:             {metrics['accuracy']:.4f}")
            print(f"Balanced Accuracy:    {metrics['balanced_accuracy']:.4f}")
            print(f"F1 Score (weighted):  {metrics['f1_weighted']:.4f}")
            print(f"F1 Score (macro):     {metrics['f1_macro']:.4f}")
            print(f"Precision (weighted): {metrics['precision_weighted']:.4f}")
            print(f"Recall (weighted):    {metrics['recall_weighted']:.4f}")
        
        return metrics
    
    def classification_report_detailed(self, y_true: pd.Series, y_pred: np.ndarray,
                                      target_names: Optional[list] = None) -> str:
        """
        Generate detailed classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            target_names: Optional list of class names
            
        Returns:
            Classification report as string
        """
        print("\n📋 DETAILED CLASSIFICATION REPORT")
        print("="*70)
        
        report = classification_report(
            y_true, y_pred,
            target_names=target_names,
            zero_division=0
        )
        
        print(report)
        return report
    
    def confusion_matrix_summary(self, y_true: pd.Series, y_pred: np.ndarray,
                                labels: Optional[list] = None) -> np.ndarray:
        """
        Generate confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: Optional list of label names
            
        Returns:
            Confusion matrix array
        """
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        
        print("\n📊 Confusion Matrix Shape:")
        print(f"   {cm.shape[0]} x {cm.shape[1]} (classes x classes)")
        
        return cm
    
    def per_class_metrics(self, y_true: pd.Series, y_pred: np.ndarray,
                         top_n: int = 10) -> pd.DataFrame:
        """
        Calculate per-class performance metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            top_n: Number of top/bottom classes to highlight
            
        Returns:
            DataFrame with per-class metrics
        """
        # Get unique classes
        classes = np.unique(y_true)
        
        # Calculate metrics for each class
        class_metrics = []
        
        for class_name in classes:
            # Binary classification for this class
            y_true_binary = (y_true == class_name).astype(int)
            y_pred_binary = (y_pred == class_name).astype(int)
            
            metrics = {
                'class': class_name,
                'support': (y_true == class_name).sum(),
                'precision': precision_score(y_true_binary, y_pred_binary, zero_division=0),
                'recall': recall_score(y_true_binary, y_pred_binary, zero_division=0),
                'f1': f1_score(y_true_binary, y_pred_binary, zero_division=0)
            }
            
            class_metrics.append(metrics)
        
        df_metrics = pd.DataFrame(class_metrics)
        df_metrics = df_metrics.sort_values('f1', ascending=False)
        
        print(f"\n📊 Per-Class Metrics (Top {top_n} by F1 Score):")
        print("="*70)
        print(df_metrics.head(top_n).to_string(index=False))
        
        print(f"\n📊 Per-Class Metrics (Bottom {top_n} by F1 Score):")
        print("="*70)
        print(df_metrics.tail(top_n).to_string(index=False))
        
        return df_metrics
    
    def evaluate_full(self, y_true: pd.Series, y_pred: np.ndarray,
                     target_names: Optional[list] = None) -> Dict[str, Any]:
        """
        Complete evaluation with all metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            target_names: Optional list of class names
            
        Returns:
            Dictionary with all evaluation results
        """
        results = {}
        
        # Overall metrics
        results['overall_metrics'] = self.evaluate(y_true, y_pred, verbose=True)
        
        # Classification report
        results['classification_report'] = self.classification_report_detailed(
            y_true, y_pred, target_names
        )
        
        # Per-class metrics
        results['per_class_metrics'] = self.per_class_metrics(y_true, y_pred)
        
        # Confusion matrix
        results['confusion_matrix'] = self.confusion_matrix_summary(y_true, y_pred)
        
        return results
    
    def compare_models(self, results_dict: Dict[str, Dict[str, float]]) -> pd.DataFrame:
        """
        Compare multiple model results.
        
        Args:
            results_dict: Dictionary mapping model names to their metrics
            
        Returns:
            DataFrame with comparison
        """
        df_comparison = pd.DataFrame(results_dict).T
        
        print("\n📊 MODEL COMPARISON")
        print("="*70)
        print(df_comparison.to_string())
        
        # Highlight best model for each metric
        print("\n🏆 Best Models by Metric:")
        for metric in df_comparison.columns:
            best_model = df_comparison[metric].idxmax()
            best_score = df_comparison[metric].max()
            print(f"   {metric:20s}: {best_model} ({best_score:.4f})")
        
        return df_comparison
