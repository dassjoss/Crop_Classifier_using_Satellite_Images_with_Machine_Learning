"""
Spectral band feature extraction from satellite data.
Based on extractor_real_juanca.py functionality.
"""

import pandas as pd
import numpy as np
import gc
from typing import Optional, List
from tqdm import tqdm


class SpectralBandExtractor:
    """
    Extracts spectral band features from satellite imagery data.
    Converts string representations of arrays to numpy arrays and extracts
    13-band spectral signatures.
    """
    
    def __init__(self, n_bands: int = 13, start_column: int = 7):
        """
        Initialize the extractor.
        
        Args:
            n_bands: Number of spectral bands to extract (default: 13)
            start_column: Column index to start extraction from (default: 7)
        """
        self.n_bands = n_bands
        self.start_column = start_column
    
    def convert_strings_to_arrays(self, df: pd.DataFrame, 
                                  verbose: bool = True) -> pd.DataFrame:
        """
        Convert string representations of arrays to numpy arrays.
        This is the exact method used by Juanca for data conversion.
        
        Args:
            df: Input DataFrame with string array representations
            verbose: Whether to print progress
            
        Returns:
            DataFrame with converted numpy arrays
        """
        if verbose:
            print(f"🔄 Converting string arrays to numpy (Juanca's method)...")
        
        df_converted = df.copy().reset_index(drop=True)
        conversions = 0
        
        for col in df_converted.columns:
            for idx in range(len(df_converted)):
                valor = df_converted.at[idx, col]
                
                if isinstance(valor, str) and valor.startswith('['):
                    try:
                        # Extract numbers from string representation
                        numeros_str = valor.strip('[]')
                        numeros = [int(x) for x in numeros_str.split()]
                        df_converted.at[idx, col] = np.array(numeros)
                        conversions += 1
                        
                        if verbose and conversions % 10000 == 0:
                            print(f"   Conversions: {conversions:,}")
                    except ValueError:
                        # Keep original value if conversion fails
                        pass
        
        if verbose:
            print(f"✅ Conversions completed: {conversions:,}")
        
        return df_converted
    
    def extract_features(self, df: pd.DataFrame, 
                        label_column: str = 'EC_hcat_n',
                        verbose: bool = True) -> Optional[pd.DataFrame]:
        """
        Extract spectral band features from converted DataFrame.
        This is the exact method used by Juanca for feature preparation.
        
        Args:
            df: DataFrame with numpy arrays in columns
            label_column: Name of the column containing labels
            verbose: Whether to print progress
            
        Returns:
            DataFrame with extracted features and labels, or None if no valid data
        """
        if verbose:
            print(f"🔄 Extracting features (Juanca's method, start_column={self.start_column})...")
        
        rows = []
        
        for idx, (_, row) in enumerate(df.iterrows()):
            label = row[label_column]
            
            # Process from start_column onwards
            for col in df.columns[self.start_column:]:
                valor = row[col]
                
                if isinstance(valor, np.ndarray):
                    if len(valor) == self.n_bands:
                        rows.append(list(valor) + [label])
            
            if verbose and idx % 1000 == 0 and idx > 0:
                print(f"   Rows processed: {idx:,}, Samples extracted: {len(rows):,}")
        
        if not rows:
            print("❌ No arrays with {self.n_bands} elements found")
            return None
        
        # Create column names
        columns = [f'banda_{i+1}' for i in range(self.n_bands)] + ['etiqueta']
        df_processed = pd.DataFrame(rows, columns=columns)
        
        if verbose:
            print(f"✅ Features extracted: {len(df_processed):,} samples")
        
        return df_processed
    
    def process_dataframe(self, df: pd.DataFrame, 
                         label_column: str = 'EC_hcat_n',
                         verbose: bool = True) -> Optional[pd.DataFrame]:
        """
        Complete processing pipeline: convert strings and extract features.
        
        Args:
            df: Input DataFrame
            label_column: Name of the column containing labels
            verbose: Whether to print progress
            
        Returns:
            DataFrame with extracted features, or None if failed
        """
        # Step 1: Convert strings to arrays
        df_converted = self.convert_strings_to_arrays(df, verbose=verbose)
        
        # Step 2: Extract features
        df_features = self.extract_features(df_converted, label_column, verbose=verbose)
        
        # Cleanup
        del df_converted
        gc.collect()
        
        return df_features
    
    def process_chunks(self, chunks: List[pd.DataFrame],
                      label_column: str = 'EC_hcat_n',
                      verbose: bool = True) -> Optional[pd.DataFrame]:
        """
        Process multiple DataFrame chunks and combine results.
        
        Args:
            chunks: List of DataFrame chunks to process
            label_column: Name of the column containing labels
            verbose: Whether to print progress
            
        Returns:
            Combined DataFrame with all extracted features
        """
        all_samples = []
        
        for chunk_num, chunk in enumerate(chunks, 1):
            if verbose:
                print(f"\n📦 Processing chunk {chunk_num}/{len(chunks)}...")
            
            features = self.process_dataframe(chunk, label_column, verbose=verbose)
            
            if features is not None and len(features) > 0:
                all_samples.append(features)
                if verbose:
                    print(f"   ✅ {len(features):,} samples from chunk {chunk_num}")
            
            # Cleanup
            del chunk, features
            gc.collect()
        
        if not all_samples:
            print("❌ No features extracted from any chunk")
            return None
        
        # Combine all chunks
        if verbose:
            print(f"\n📊 Combining {len(all_samples)} chunks...")
        
        df_final = pd.concat(all_samples, ignore_index=True)
        
        if verbose:
            print(f"✅ Total samples extracted: {len(df_final):,}")
        
        return df_final
    
    def get_band_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate statistics for each spectral band.
        
        Args:
            df: DataFrame with extracted features
            
        Returns:
            DataFrame with band statistics
        """
        band_cols = [f'banda_{i+1}' for i in range(self.n_bands)]
        
        if not all(col in df.columns for col in band_cols):
            raise ValueError("DataFrame does not contain all expected band columns")
        
        stats = df[band_cols].describe()
        
        print("\n📊 Spectral Band Statistics:")
        print("="*70)
        print(stats)
        
        return stats
