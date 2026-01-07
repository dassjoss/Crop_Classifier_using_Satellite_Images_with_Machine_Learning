"""
Parquet to CSV converter with memory-efficient processing.
Based on Pasar_csv.py functionality.
"""

import pyarrow.parquet as pq
import pyarrow as pa
import csv
from tqdm import tqdm
import os
import gc
from pathlib import Path


class ParquetConverter:
    """
    Converts Parquet files to CSV format with memory-efficient batch processing.
    """
    
    def __init__(self, batch_size: int = 10000, sub_batch_size: int = 1000):
        """
        Initialize the converter.
        
        Args:
            batch_size: Number of rows to process in each batch
            sub_batch_size: Number of rows to process in sub-batches
        """
        self.batch_size = batch_size
        self.sub_batch_size = sub_batch_size
        
        # Configure PyArrow for minimal memory usage
        os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"
    
    def convert(self, input_file: str, output_file: Optional[str] = None, 
                overwrite: bool = False) -> bool:
        """
        Convert a Parquet file to CSV format.
        
        Args:
            input_file: Path to input Parquet file
            output_file: Path to output CSV file (auto-generated if None)
            overwrite: Whether to overwrite existing output file
            
        Returns:
            True if conversion successful, False otherwise
        """
        input_path = Path(input_file)
        
        if not input_path.exists():
            print(f"❌ File not found: {input_file}")
            return False
        
        # Generate output filename if not provided
        if output_file is None:
            output_file = str(input_path.with_suffix('.csv'))
        
        output_path = Path(output_file)
        
        # Check if output already exists
        if output_path.exists() and not overwrite:
            print(f"⚠️  File {output_file} already exists.")
            print("   Delete it or set overwrite=True to replace.")
            return False
        
        try:
            return self._convert_with_batches(str(input_path), str(output_path))
        except Exception as e:
            print(f"❌ Error during conversion: {str(e)}")
            # Try to remove incomplete file
            if output_path.exists():
                try:
                    output_path.unlink()
                    print(f"🧹 Removed incomplete file: {output_file}")
                except:
                    pass
            return False
    
    def _convert_with_batches(self, input_file: str, output_file: str) -> bool:
        """
        Internal method to perform batch conversion.
        
        Args:
            input_file: Path to input Parquet file
            output_file: Path to output CSV file
            
        Returns:
            True if successful
        """
        # Open Parquet file
        parquet_file = pq.ParquetFile(input_file)
        total_rows = parquet_file.metadata.num_rows
        
        print(f"📦 Converting: {input_file} → {output_file}")
        print(f"📊 Total rows: {total_rows:,}")
        
        # Get schema for column names
        schema = parquet_file.schema_arrow
        column_names = schema.names
        
        with tqdm(total=total_rows, desc="Progress", unit="rows") as pbar, \
             open(output_file, 'w', newline='', encoding='utf-8') as csv_file:
            
            writer = csv.writer(csv_file)
            writer.writerow(column_names)  # Write headers
            
            # Process in batches
            for batch in parquet_file.iter_batches(batch_size=self.batch_size):
                # Process sub-batches within each batch
                start_idx = 0
                while start_idx < batch.num_rows:
                    end_idx = min(start_idx + self.sub_batch_size, batch.num_rows)
                    small_batch = batch.slice(start_idx, end_idx - start_idx)
                    
                    # Convert to pandas for current sub-batch only
                    df = small_batch.to_pandas()
                    
                    # Write rows to CSV
                    for _, row in df.iterrows():
                        writer.writerow(row.values.tolist())
                    
                    # Update progress
                    pbar.update(len(df))
                    
                    # Explicit memory cleanup
                    del df
                    gc.collect()
                    
                    start_idx = end_idx
                
                # Clean up batch
                del batch
                gc.collect()
        
        print(f"✅ Conversion completed: {output_file}")
        return True
    
    def convert_multiple(self, input_files: list[str], output_dir: Optional[str] = None,
                        overwrite: bool = False) -> dict[str, bool]:
        """
        Convert multiple Parquet files to CSV.
        
        Args:
            input_files: List of input Parquet file paths
            output_dir: Directory for output files (same as input if None)
            overwrite: Whether to overwrite existing files
            
        Returns:
            Dictionary mapping input files to conversion success status
        """
        results = {}
        
        for input_file in input_files:
            input_path = Path(input_file)
            
            if output_dir:
                output_file = Path(output_dir) / input_path.with_suffix('.csv').name
            else:
                output_file = input_path.with_suffix('.csv')
            
            success = self.convert(str(input_path), str(output_file), overwrite)
            results[input_file] = success
        
        return results


# Convenience function for direct use
def convert_parquet_to_csv(input_file: str, output_file: Optional[str] = None,
                          batch_size: int = 10000, overwrite: bool = False) -> bool:
    """
    Quick function to convert a Parquet file to CSV.
    
    Args:
        input_file: Path to input Parquet file
        output_file: Path to output CSV file (auto-generated if None)
        batch_size: Batch size for processing
        overwrite: Whether to overwrite existing file
        
    Returns:
        True if successful, False otherwise
    """
    converter = ParquetConverter(batch_size=batch_size)
    return converter.convert(input_file, output_file, overwrite)
