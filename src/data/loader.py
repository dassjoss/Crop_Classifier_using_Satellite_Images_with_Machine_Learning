"""
Data loader module for handling Parquet and CSV files with memory-efficient chunking.
"""

import pandas as pd
import os
from pathlib import Path
from typing import Optional, Generator


class DataLoader:
    """
    Handles loading of Parquet and CSV files with efficient memory management.
    """
    
    def __init__(self, chunk_size: int = 500):
        """
        Initialize the DataLoader.
        
        Args:
            chunk_size: Number of rows to load at a time
        """
        self.chunk_size = chunk_size
    
    def load_parquet(self, file_path: str) -> pd.DataFrame:
        """
        Load a Parquet file into a DataFrame.
        
        Args:
            file_path: Path to the Parquet file
            
        Returns:
            DataFrame with the loaded data
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        print(f"📊 Loading Parquet file: {file_path}")
        df = pd.read_parquet(file_path)
        print(f"✅ Loaded {len(df):,} rows")
        return df
    
    def load_csv(self, file_path: str) -> pd.DataFrame:
        """
        Load a CSV file into a DataFrame.
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            DataFrame with the loaded data
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        print(f"📁 Loading CSV file: {file_path}")
        df = pd.read_csv(file_path, low_memory=False)
        print(f"✅ Loaded {len(df):,} rows")
        return df
    
    def load_csv_chunks(self, file_path: str) -> Generator[pd.DataFrame, None, None]:
        """
        Load a CSV file in chunks for memory-efficient processing.
        
        Args:
            file_path: Path to the CSV file
            
        Yields:
            DataFrame chunks
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        print(f"📁 Loading CSV in chunks of {self.chunk_size}: {file_path}")
        
        for chunk_num, chunk in enumerate(pd.read_csv(file_path, chunksize=self.chunk_size, low_memory=False), 1):
            print(f"📦 Chunk {chunk_num}: {len(chunk)} rows")
            yield chunk
    
    def load_parquet_chunks(self, file_path: str) -> Generator[pd.DataFrame, None, None]:
        """
        Load a Parquet file in chunks for memory-efficient processing.
        
        Args:
            file_path: Path to the Parquet file
            
        Yields:
            DataFrame chunks
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        print(f"📊 Loading Parquet in chunks of {self.chunk_size}: {file_path}")
        
        # Load full dataframe and split into chunks
        df = pd.read_parquet(file_path)
        total_rows = len(df)
        
        for start_idx in range(0, total_rows, self.chunk_size):
            end_idx = min(start_idx + self.chunk_size, total_rows)
            chunk = df.iloc[start_idx:end_idx]
            chunk_num = (start_idx // self.chunk_size) + 1
            print(f"📦 Chunk {chunk_num}: {len(chunk)} rows")
            yield chunk
    
    def auto_load(self, file_path: str) -> pd.DataFrame:
        """
        Automatically detect file type and load accordingly.
        
        Args:
            file_path: Path to the file (Parquet or CSV)
            
        Returns:
            DataFrame with the loaded data
        """
        file_path = Path(file_path)
        
        if file_path.suffix.lower() == '.parquet':
            return self.load_parquet(str(file_path))
        elif file_path.suffix.lower() == '.csv':
            return self.load_csv(str(file_path))
        else:
            raise ValueError(f"Unsupported file type: {file_path.suffix}")
    
    def auto_load_chunks(self, file_path: str) -> Generator[pd.DataFrame, None, None]:
        """
        Automatically detect file type and load in chunks.
        
        Args:
            file_path: Path to the file (Parquet or CSV)
            
        Yields:
            DataFrame chunks
        """
        file_path = Path(file_path)
        
        if file_path.suffix.lower() == '.parquet':
            yield from self.load_parquet_chunks(str(file_path))
        elif file_path.suffix.lower() == '.csv':
            yield from self.load_csv_chunks(str(file_path))
        else:
            raise ValueError(f"Unsupported file type: {file_path.suffix}")
