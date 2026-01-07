"""
Data preprocessing module for cleaning and filtering crop data.
"""

import pandas as pd
import numpy as np
from typing import List, Optional
import gc


class DataPreprocessor:
    """
    Handles data preprocessing tasks including filtering, cleaning, and validation.
    """
    
    def __init__(self, target_crops: Optional[List[str]] = None):
        """
        Initialize the preprocessor.
        
        Args:
            target_crops: List of target crop names to filter
        """
        self.target_crops = target_crops
    
    def filter_by_crops(self, df: pd.DataFrame, crop_column: str = 'EC_hcat_n',
                        crops: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Filter DataFrame to keep only specified crops.
        
        Args:
            df: Input DataFrame
            crop_column: Name of the column containing crop types
            crops: List of crops to keep (uses self.target_crops if None)
            
        Returns:
            Filtered DataFrame
        """
        if crops is None:
            crops = self.target_crops
        
        if crops is None:
            raise ValueError("No target crops specified")
        
        if crop_column not in df.columns:
            raise ValueError(f"Column '{crop_column}' not found in DataFrame")
        
        original_count = len(df)
        df_filtered = df[df[crop_column].isin(crops)].copy()
        filtered_count = len(df_filtered)
        
        print(f"🎯 Filtered: {filtered_count:,} / {original_count:,} rows "
              f"({filtered_count/original_count*100:.1f}%) match target crops")
        
        return df_filtered
    
    def remove_duplicates(self, df: pd.DataFrame, subset: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Remove duplicate rows from DataFrame.
        
        Args:
            df: Input DataFrame
            subset: Columns to consider for identifying duplicates
            
        Returns:
            DataFrame without duplicates
        """
        original_count = len(df)
        df_clean = df.drop_duplicates(subset=subset).copy()
        removed_count = original_count - len(df_clean)
        
        if removed_count > 0:
            print(f"🧹 Removed {removed_count:,} duplicate rows")
        
        return df_clean
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'drop',
                             fill_value: any = None) -> pd.DataFrame:
        """
        Handle missing values in DataFrame.
        
        Args:
            df: Input DataFrame
            strategy: Strategy to handle missing values ('drop', 'fill')
            fill_value: Value to use when strategy is 'fill'
            
        Returns:
            DataFrame with handled missing values
        """
        original_count = len(df)
        
        if strategy == 'drop':
            df_clean = df.dropna().copy()
            removed_count = original_count - len(df_clean)
            if removed_count > 0:
                print(f"🧹 Dropped {removed_count:,} rows with missing values")
        elif strategy == 'fill':
            df_clean = df.fillna(fill_value).copy()
            print(f"📝 Filled missing values with: {fill_value}")
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        return df_clean
    
    def validate_data_types(self, df: pd.DataFrame, expected_types: dict) -> bool:
        """
        Validate that columns have expected data types.
        
        Args:
            df: Input DataFrame
            expected_types: Dictionary mapping column names to expected types
            
        Returns:
            True if all types match, False otherwise
        """
        all_valid = True
        
        for col, expected_type in expected_types.items():
            if col not in df.columns:
                print(f"⚠️  Column '{col}' not found in DataFrame")
                all_valid = False
                continue
            
            actual_type = df[col].dtype
            if actual_type != expected_type:
                print(f"⚠️  Column '{col}': expected {expected_type}, got {actual_type}")
                all_valid = False
        
        if all_valid:
            print("✅ All data types are valid")
        
        return all_valid
    
    def get_crop_distribution(self, df: pd.DataFrame, 
                             crop_column: str = 'EC_hcat_n') -> pd.Series:
        """
        Get the distribution of crops in the dataset.
        
        Args:
            df: Input DataFrame
            crop_column: Name of the column containing crop types
            
        Returns:
            Series with crop counts
        """
        if crop_column not in df.columns:
            raise ValueError(f"Column '{crop_column}' not found in DataFrame")
        
        distribution = df[crop_column].value_counts()
        
        print(f"\n📊 Crop Distribution ({len(distribution)} crops):")
        print("="*60)
        for crop, count in distribution.head(20).items():
            percentage = count / len(df) * 100
            print(f"   {crop:50s}: {count:8,} ({percentage:5.2f}%)")
        
        if len(distribution) > 20:
            print(f"   ... and {len(distribution) - 20} more crops")
        
        return distribution
    
    def clean_memory(self):
        """Force garbage collection to free memory."""
        gc.collect()
        print("🧹 Memory cleaned")
