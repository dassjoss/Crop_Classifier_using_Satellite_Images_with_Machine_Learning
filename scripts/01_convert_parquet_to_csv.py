#!/usr/bin/env python3
"""
Script 01: Convert Parquet files to CSV format
Usage: python 01_convert_parquet_to_csv.py <input_file> [output_file]
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.converter import ParquetConverter
from config.paths import RAW_DATA_DIR, PROCESSED_DATA_DIR


def main():
    parser = argparse.ArgumentParser(
        description='Convert Parquet files to CSV format'
    )
    parser.add_argument(
        'input_file',
        type=str,
        help='Path to input Parquet file'
    )
    parser.add_argument(
        '--output',
        '-o',
        type=str,
        default=None,
        help='Path to output CSV file (auto-generated if not provided)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=10000,
        help='Batch size for processing (default: 10000)'
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Overwrite output file if it exists'
    )
    
    args = parser.parse_args()
    
    # Convert file
    print(f"🔄 Converting Parquet to CSV")
    print(f"   Input:  {args.input_file}")
    if args.output:
        print(f"   Output: {args.output}")
    print()
    
    converter = ParquetConverter(batch_size=args.batch_size)
    success = converter.convert(
        input_file=args.input_file,
        output_file=args.output,
        overwrite=args.overwrite
    )
    
    if success:
        print("\n✅ Conversion completed successfully!")
    else:
        print("\n❌ Conversion failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
