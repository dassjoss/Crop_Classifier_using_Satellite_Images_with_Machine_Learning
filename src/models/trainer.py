"""
Model training module for crop classification.
Based on juanca_pausable.py training functionality.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional, Dict, Any
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    """
    Handles training of classification models for crop identification.
    """
    
    def __init__(self, model_type: str = 'random_forest',
                 random_state: int = 42, n_jobs: int = -1):
        """
        Initialize the trainer.
        
        Args:
            model_type: Type of model to train ('random_forest', etc.)
            random_state: Random seed for reproducibility
            n_jobs: Number of CPU cores to use (-1 for all)
        """
        self.model_type = model_type
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.model = None
        self.feature_names = None
    
    def create_model(self, **kwargs) -> Any:
        """
        Create a model instance with specified parameters.
        
        Args:
            **kwargs: Model-specific parameters
            
        Returns:
            Initialized model
        """
        if self.model_type == 'random_forest':
            default_params = {
                'n_estimators': 100,
                'max_depth': None,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'random_state': self.random_state,
                'n_jobs': self.n_jobs,
                'verbose': 1
            }
            # Update with user-provided parameters
            default_params.update(kwargs)
            
            print(f"🌲 Creating RandomForest with parameters:")
            for key, value in default_params.items():
                if key != 'n_jobs':
                    print(f"   {key}: {value}")
            
            return RandomForestClassifier(**default_params)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def split_data(self, X: pd.DataFrame, y: pd.Series,
                  test_size: float = 0.2,
                  stratify: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, 
                                                   pd.Series, pd.Series]:
        """
        Split data into training and testing sets.
        
        Args:
            X: Feature DataFrame
            y: Label Series
            test_size: Proportion of data for testing
            stratify: Whether to stratify split by labels
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        print(f"🔄 Splitting data (test_size={test_size}, stratify={stratify})...")
        
        stratify_param = y if stratify else None
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=stratify_param
        )
        
        print(f"✅ Data split complete:")
        print(f"   Training: {len(X_train):,} samples ({len(X_train)/len(X)*100:.1f}%)")
        print(f"   Testing:  {len(X_test):,} samples ({len(X_test)/len(X)*100:.1f}%)")
        
        return X_train, X_test, y_train, y_test
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
             model_params: Optional[Dict] = None,
             verbose: bool = True) -> Any:
        """
        Train the model on training data.
        
        Args:
            X_train: Training features
            y_train: Training labels
            model_params: Optional model parameters
            verbose: Whether to print progress
            
        Returns:
            Trained model
        """
        if verbose:
            print(f"\n🎯 Training {self.model_type} model...")
            print(f"   Training samples: {len(X_train):,}")
            print(f"   Number of features: {X_train.shape[1]}")
            print(f"   Number of classes: {y_train.nunique()}")
        
        # Store feature names
        self.feature_names = list(X_train.columns)
        
        # Create model
        params = model_params or {}
        self.model = self.create_model(**params)
        
        # Train model
        if verbose:
            print(f"   Starting training...")
        
        self.model.fit(X_train, y_train)
        
        if verbose:
            print(f"✅ Training completed!")
        
        return self.model
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions with the trained model.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Array of predictions
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Array of prediction probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        if not hasattr(self.model, 'predict_proba'):
            raise ValueError("Model does not support probability predictions")
        
        return self.model.predict_proba(X)
    
    def save_model(self, filepath: str, verbose: bool = True):
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path to save the model
            verbose: Whether to print confirmation
        """
        if self.model is None:
            raise ValueError("No model to save. Train a model first.")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model and metadata
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'model_type': self.model_type,
            'random_state': self.random_state
        }
        
        joblib.dump(model_data, filepath)
        
        if verbose:
            print(f"💾 Model saved: {filepath}")
    
    def load_model(self, filepath: str, verbose: bool = True):
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to the saved model
            verbose: Whether to print confirmation
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.feature_names = model_data.get('feature_names')
        self.model_type = model_data.get('model_type', 'unknown')
        self.random_state = model_data.get('random_state', 42)
        
        if verbose:
            print(f"📂 Model loaded: {filepath}")
            print(f"   Model type: {self.model_type}")
            if self.feature_names:
                print(f"   Features: {len(self.feature_names)}")
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance from the trained model.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importances
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        if not hasattr(self.model, 'feature_importances_'):
            raise ValueError("Model does not provide feature importances")
        
        importances = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        })
        
        importances = importances.sort_values('importance', ascending=False)
        
        print(f"\n📊 Top {top_n} Feature Importances:")
        print("="*60)
        for idx, row in importances.head(top_n).iterrows():
            print(f"   {row['feature']:20s}: {row['importance']:.6f}")
        
        return importances.head(top_n)
    
    def train_full_pipeline(self, X: pd.DataFrame, y: pd.Series,
                           test_size: float = 0.2,
                           model_params: Optional[Dict] = None,
                           save_path: Optional[str] = None) -> Tuple[Any, Dict]:
        """
        Complete training pipeline: split, train, and optionally save.
        
        Args:
            X: Feature DataFrame
            y: Label Series
            test_size: Test set proportion
            model_params: Optional model parameters
            save_path: Optional path to save trained model
            
        Returns:
            Tuple of (trained_model, data_splits)
        """
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(X, y, test_size)
        
        # Train model
        model = self.train(X_train, y_train, model_params)
        
        # Save if path provided
        if save_path:
            self.save_model(save_path)
        
        # Return model and splits for evaluation
        data_splits = {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test
        }
        
        return model, data_splits
