"""
Data balancing using SMOTE and other techniques.
Based on juanca_pausable.py SMOTE functionality.
"""

import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class DataBalancer:
    """
    Handles class imbalance using SMOTE (Synthetic Minority Over-sampling Technique).
    """
    
    def __init__(self, strategy: str = 'auto', k_neighbors: int = 5, 
                 random_state: int = 42):
        """
        Initialize the data balancer.
        
        Args:
            strategy: SMOTE sampling strategy ('auto', 'minority', 'not majority', or dict)
            k_neighbors: Number of nearest neighbors for SMOTE
            random_state: Random seed for reproducibility
        """
        self.strategy = strategy
        self.k_neighbors = k_neighbors
        self.random_state = random_state
        self.smote = None
    
    def apply_smote(self, X: pd.DataFrame, y: pd.Series,
                   verbose: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Apply SMOTE to balance the dataset.
        
        Args:
            X: Feature DataFrame
            y: Label Series
            verbose: Whether to print progress
            
        Returns:
            Tuple of (balanced_X, balanced_y)
        """
        if verbose:
            print("🔄 Applying SMOTE for class balancing...")
            print(f"   Strategy: {self.strategy}")
            print(f"   K-neighbors: {self.k_neighbors}")
        
        # Get original class distribution
        original_distribution = y.value_counts()
        
        if verbose:
            print(f"\n📊 Original class distribution:")
            for class_name, count in original_distribution.head(10).items():
                print(f"   {class_name}: {count:,}")
            if len(original_distribution) > 10:
                print(f"   ... and {len(original_distribution) - 10} more classes")
        
        try:
            # Create and apply SMOTE
            self.smote = SMOTE(
                sampling_strategy=self.strategy,
                k_neighbors=self.k_neighbors,
                random_state=self.random_state,
                n_jobs=-1
            )
            
            X_balanced, y_balanced = self.smote.fit_resample(X, y)
            
            # Get balanced class distribution
            balanced_distribution = pd.Series(y_balanced).value_counts()
            
            if verbose:
                print(f"\n📊 Balanced class distribution:")
                for class_name, count in balanced_distribution.head(10).items():
                    print(f"   {class_name}: {count:,}")
                if len(balanced_distribution) > 10:
                    print(f"   ... and {len(balanced_distribution) - 10} more classes")
                
                print(f"\n✅ SMOTE applied successfully")
                print(f"   Original samples: {len(X):,}")
                print(f"   Balanced samples: {len(X_balanced):,}")
                print(f"   Synthetic samples added: {len(X_balanced) - len(X):,}")
            
            return pd.DataFrame(X_balanced, columns=X.columns), pd.Series(y_balanced)
        
        except Exception as e:
            print(f"❌ Error applying SMOTE: {e}")
            print("   Returning original data without balancing")
            return X, y
    
    def check_class_balance(self, y: pd.Series, threshold: float = 0.1) -> bool:
        """
        Check if classes are reasonably balanced.
        
        Args:
            y: Label Series
            threshold: Minimum proportion for a class to be considered balanced
            
        Returns:
            True if balanced, False otherwise
        """
        distribution = y.value_counts(normalize=True)
        min_proportion = distribution.min()
        max_proportion = distribution.max()
        
        print(f"\n📊 Class balance check:")
        print(f"   Smallest class: {min_proportion:.2%}")
        print(f"   Largest class: {max_proportion:.2%}")
        print(f"   Ratio: {min_proportion/max_proportion:.2%}")
        
        is_balanced = min_proportion >= threshold
        
        if is_balanced:
            print(f"   ✅ Classes are reasonably balanced (min >= {threshold:.0%})")
        else:
            print(f"   ⚠️  Classes are imbalanced (min < {threshold:.0%})")
            print(f"   Consider applying SMOTE or other balancing techniques")
        
        return is_balanced
    
    def intelligent_smote(self, X: pd.DataFrame, y: pd.Series,
                         min_samples_threshold: int = 100,
                         verbose: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Apply SMOTE intelligently based on class distribution.
        Only apply to classes below threshold.
        
        Args:
            X: Feature DataFrame
            y: Label Series
            min_samples_threshold: Minimum samples per class before applying SMOTE
            verbose: Whether to print progress
            
        Returns:
            Tuple of (balanced_X, balanced_y)
        """
        distribution = y.value_counts()
        classes_below_threshold = distribution[distribution < min_samples_threshold]
        
        if len(classes_below_threshold) == 0:
            if verbose:
                print("✅ All classes have sufficient samples, SMOTE not needed")
            return X, y
        
        if verbose:
            print(f"⚠️  {len(classes_below_threshold)} classes below {min_samples_threshold} samples")
            print(f"   Applying intelligent SMOTE...")
        
        # Calculate target samples for underrepresented classes
        target_distribution = {}
        for class_name in y.unique():
            current_count = distribution[class_name]
            if current_count < min_samples_threshold:
                target_distribution[class_name] = min_samples_threshold
        
        if target_distribution:
            self.strategy = target_distribution
            return self.apply_smote(X, y, verbose=verbose)
        else:
            return X, y
    
    def undersample(self, X: pd.DataFrame, y: pd.Series,
                   max_samples_per_class: int = 10000) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Undersample majority classes to prevent overfitting.
        
        Args:
            X: Feature DataFrame
            y: Label Series
            max_samples_per_class: Maximum samples to keep per class
            
        Returns:
            Tuple of (undersampled_X, undersampled_y)
        """
        print(f"🔄 Undersampling to max {max_samples_per_class:,} samples per class...")
        
        X_undersampled = []
        y_undersampled = []
        
        for class_name in y.unique():
            class_mask = y == class_name
            X_class = X[class_mask]
            y_class = y[class_mask]
            
            if len(X_class) > max_samples_per_class:
                # Random sample
                indices = np.random.choice(len(X_class), max_samples_per_class, replace=False)
                X_class = X_class.iloc[indices]
                y_class = y_class.iloc[indices]
            
            X_undersampled.append(X_class)
            y_undersampled.append(y_class)
        
        X_result = pd.concat(X_undersampled, ignore_index=True)
        y_result = pd.concat(y_undersampled, ignore_index=True)
        
        print(f"✅ Undersampling complete:")
        print(f"   Original: {len(X):,} samples")
        print(f"   Undersampled: {len(X_result):,} samples")
        
        return X_result, y_result
