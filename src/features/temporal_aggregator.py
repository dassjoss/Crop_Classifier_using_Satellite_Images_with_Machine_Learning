"""
Temporal aggregation of spectral features.
"""

import pandas as pd
import numpy as np
from typing import List, Dict


class TemporalAggregator:
    """
    Aggregates temporal spectral data across time periods.
    """
    
    def __init__(self, aggregation_functions: List[str] = None):
        """
        Initialize the temporal aggregator.
        
        Args:
            aggregation_functions: List of aggregation functions to apply
                                 (e.g., ['mean', 'std', 'min', 'max'])
        """
        if aggregation_functions is None:
            aggregation_functions = ['mean', 'std', 'min', 'max']
        
        self.aggregation_functions = aggregation_functions
    
    def aggregate_by_field(self, df: pd.DataFrame, 
                          field_id_column: str,
                          band_columns: List[str],
                          label_column: str = 'etiqueta') -> pd.DataFrame:
        """
        Aggregate spectral data by field ID.
        
        Args:
            df: Input DataFrame with spectral features
            field_id_column: Column name for field identifier
            band_columns: List of spectral band column names
            label_column: Column name for labels
            
        Returns:
            DataFrame with aggregated features per field
        """
        if field_id_column not in df.columns:
            raise ValueError(f"Field ID column '{field_id_column}' not found")
        
        # Prepare aggregation dictionary
        agg_dict = {}
        for band in band_columns:
            if band in df.columns:
                agg_dict[band] = self.aggregation_functions
        
        # Add label (take first occurrence)
        if label_column in df.columns:
            agg_dict[label_column] = 'first'
        
        # Perform aggregation
        df_agg = df.groupby(field_id_column).agg(agg_dict).reset_index()
        
        # Flatten column names
        df_agg.columns = [
            f"{col[0]}_{col[1]}" if col[1] else col[0] 
            for col in df_agg.columns
        ]
        
        print(f"✅ Aggregated {len(df):,} samples to {len(df_agg):,} fields")
        
        return df_agg
    
    def aggregate_temporal_series(self, df: pd.DataFrame,
                                 time_column: str,
                                 band_columns: List[str]) -> pd.DataFrame:
        """
        Aggregate temporal series of spectral data.
        
        Args:
            df: Input DataFrame with temporal spectral data
            time_column: Column name for timestamps
            band_columns: List of spectral band column names
            
        Returns:
            DataFrame with temporal aggregations
        """
        if time_column not in df.columns:
            raise ValueError(f"Time column '{time_column}' not found")
        
        # Sort by time
        df_sorted = df.sort_values(time_column).copy()
        
        # Calculate temporal features
        temporal_features = {}
        
        for band in band_columns:
            if band in df_sorted.columns:
                for func in self.aggregation_functions:
                    col_name = f"{band}_temporal_{func}"
                    if func == 'mean':
                        temporal_features[col_name] = df_sorted[band].mean()
                    elif func == 'std':
                        temporal_features[col_name] = df_sorted[band].std()
                    elif func == 'min':
                        temporal_features[col_name] = df_sorted[band].min()
                    elif func == 'max':
                        temporal_features[col_name] = df_sorted[band].max()
        
        return pd.DataFrame([temporal_features])
