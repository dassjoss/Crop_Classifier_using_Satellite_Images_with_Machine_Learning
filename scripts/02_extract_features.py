#!/usr/bin/env python3
"""
Script 02: Extract spectral features from satellite data
Usage: python 02_extract_features.py <input_file> --output <output_file>
"""

import sys
import argparse
from pathlib import Path
import joblib

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.features.extractor import SpectralBandExtractor
from config.settings import TARGET_CROPS, CHUNK_SIZE
from config.paths import RAW_DATA_DIR, PROCESSED_DATA_DIR, BACKUP_DIR


def main():
    parser = argparse.ArgumentParser(
        description='Extract spectral band features from satellite data'
    )
    parser.add_argument(
        'input_file',
        type=str,
        help='Path to input data file (Parquet or CSV)'
    )
    parser.add_argument(
        '--output',
        '-o',
        type=str,
        required=True,
        help='Path to output file (joblib format)'
    )
    parser.add_argument(
        '--chunk-size',
        type=int,
        default=CHUNK_SIZE,
        help=f'Chunk size for processing (default: {CHUNK_SIZE})'
    )
    parser.add_argument(
        '--no-filter',
        action='store_true',
        help='Do not filter by target crops'
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print("🌾 SPECTRAL FEATURE EXTRACTION")
    print("="*70)
    print(f"Input file:  {args.input_file}")
    print(f"Output file: {args.output}")
    print(f"Chunk size:  {args.chunk_size}")
    print()
    
    # Initialize components
    loader = DataLoader(chunk_size=args.chunk_size)
    preprocessor = DataPreprocessor(target_crops=TARGET_CROPS)
    extractor = SpectralBandExtractor(n_bands=13, start_column=7)
    
    # Process in chunks
    all_features = []
    chunk_count = 0
    
    print("📊 Processing data in chunks...")
    print()
    
    for chunk in loader.auto_load_chunks(args.input_file):
        chunk_count += 1
        print(f"\n{'='*70}")
        print(f"📦 CHUNK {chunk_count}")
        print(f"{'='*70}")
        
        # Filter by target crops if requested
        if not args.no_filter:
            chunk = preprocessor.filter_by_crops(chunk)
        
        if len(chunk) == 0:
            print("⚠️  No data after filtering, skipping chunk")
            continue
        
        # Extract features
        features = extractor.process_dataframe(chunk, verbose=True)
        
        if features is not None and len(features) > 0:
            all_features.append(features)
            print(f"✅ Extracted {len(features):,} samples from chunk {chunk_count}")
        
        # Cleanup
        del chunk, features
        preprocessor.clean_memory()
    
    # Combine all features
    if all_features:
        print(f"\n{'='*70}")
        print(f"📊 COMBINING RESULTS")
        print(f"{'='*70}")
        print(f"Total chunks processed: {chunk_count}")
        print(f"Chunks with data: {len(all_features)}")
        
        import pandas as pd
        df_final = pd.concat(all_features, ignore_index=True)
        
        print(f"✅ Total samples extracted: {len(df_final):,}")
        
        # Show distribution
        print("\n📊 Crop distribution:")
        distribution = df_final['etiqueta'].value_counts()
        for crop, count in distribution.head(10).items():
            print(f"   {crop}: {count:,}")
        if len(distribution) > 10:
            print(f"   ... and {len(distribution) - 10} more crops")
        
        # Save results
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"\n💾 Saving results to: {output_path}")
        joblib.dump(df_final, output_path)
        
        print("\n✅ Feature extraction completed successfully!")
    else:
        print("\n❌ No features extracted!")
        sys.exit(1)


if __name__ == "__main__":
    main()
