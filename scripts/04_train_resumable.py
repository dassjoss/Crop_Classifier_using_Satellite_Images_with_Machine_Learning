#!/usr/bin/env python3
"""
Script 04: Train model with resumable progress tracking
Usage: python 04_train_resumable.py [--country COUNTRY] [--reset]
"""

import sys
import argparse
from pathlib import Path
import joblib
import pandas as pd
import os

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.features.extractor import SpectralBandExtractor
from src.models.trainer import ModelTrainer
from src.models.balancer import DataBalancer
from src.models.evaluator import ModelEvaluator
from src.utils.progress_tracker import ProgressTracker
from src.utils.memory_manager import MemoryManager
from config.settings import (
    TARGET_CROPS, CHUNK_SIZE, MEMORIA_LIMITE,
    RANDOM_SEED, TEST_SIZE, RF_N_ESTIMATORS,
    SMOTE_STRATEGY, SMOTE_K_NEIGHBORS
)
from config.paths import RAW_DATA_DIR, BACKUP_DIR, TRAINED_MODELS_DIR


def process_country(country: str, progress: ProgressTracker, 
                   memory_mgr: MemoryManager) -> pd.DataFrame:
    """Process a single country's data."""
    
    # Check if already completed
    if progress.is_file_complete(country):
        print(f"✅ {country} already completed")
        
        # Try to load existing backup
        backup_file = BACKUP_DIR / f'features_{country.lower()}.joblib'
        if backup_file.exists():
            print(f"📂 Loading existing features: {backup_file}")
            return joblib.load(backup_file)
        else:
            print(f"⚠️  No backup found, will reprocess")
    
    # Find data file
    parquet_file = RAW_DATA_DIR / f'{country}.parquet'
    csv_file = RAW_DATA_DIR / f'{country}.csv'
    
    if parquet_file.exists():
        input_file = parquet_file
    elif csv_file.exists():
        input_file = csv_file
    else:
        print(f"❌ No data file found for {country}")
        return None
    
    print(f"\n{'='*70}")
    print(f"📁 PROCESSING: {country}")
    print(f"   File: {input_file}")
    print(f"{'='*70}")
    
    # Initialize components
    loader = DataLoader(chunk_size=CHUNK_SIZE)
    preprocessor = DataPreprocessor(target_crops=TARGET_CROPS)
    extractor = SpectralBandExtractor(n_bands=13, start_column=7)
    
    # Process in chunks
    all_features = []
    chunk_start = progress.get_custom(f'{country}_chunk', 0)
    
    for chunk_num, chunk in enumerate(loader.auto_load_chunks(str(input_file)), 1):
        # Skip already processed chunks
        if chunk_num <= chunk_start:
            continue
        
        # Check if should continue
        if not progress.wait_if_paused():
            print("🛑 Processing stopped")
            return None
        
        # Check memory
        if not memory_mgr.check_memory():
            memory_mgr.wait_for_memory(timeout=60)
        
        print(f"\n📦 Chunk {chunk_num}")
        
        # Filter and extract
        chunk = preprocessor.filter_by_crops(chunk)
        if len(chunk) == 0:
            continue
        
        features = extractor.process_dataframe(chunk, verbose=True)
        if features is not None and len(features) > 0:
            all_features.append(features)
        
        # Update progress
        progress.update_custom(f'{country}_chunk', chunk_num)
        progress.update(current_file=country, current_chunk=chunk_num)
        
        # Save progress every 10 chunks
        if chunk_num % 10 == 0:
            progress.save_progress()
        
        # Cleanup
        del chunk, features
        memory_mgr.cleanup(verbose=False)
    
    # Combine and save
    if all_features:
        df_final = pd.concat(all_features, ignore_index=True)
        print(f"\n✅ {country}: {len(df_final):,} samples extracted")
        
        # Save backup
        backup_file = BACKUP_DIR / f'features_{country.lower()}.joblib'
        backup_file.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(df_final, backup_file)
        print(f"💾 Backup saved: {backup_file}")
        
        # Mark complete
        progress.mark_file_complete(country)
        
        return df_final
    
    return None


def main():
    parser = argparse.ArgumentParser(
        description='Train model with resumable progress tracking'
    )
    parser.add_argument(
        '--country',
        '-c',
        type=str,
        default=None,
        choices=['Estonia', 'Latvia', 'Portugal'],
        help='Process only specific country'
    )
    parser.add_argument(
        '--reset',
        action='store_true',
        help='Reset progress and start from scratch'
    )
    parser.add_argument(
        '--no-smote',
        action='store_true',
        help='Skip SMOTE balancing'
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print("⏯️  RESUMABLE MODEL TRAINING")
    print("="*70)
    
    # Initialize progress tracker and memory manager
    progress = ProgressTracker(
        progress_file='progress_training.json',
        enable_controls=True
    )
    
    if args.reset:
        progress.reset()
    
    memory_mgr = MemoryManager(memory_limit=MEMORIA_LIMITE)
    memory_mgr.print_memory_status()
    
    # Process countries
    countries = [args.country] if args.country else ['Estonia', 'Latvia', 'Portugal']
    
    all_data = []
    for country in countries:
        data = process_country(country, progress, memory_mgr)
        if data is not None:
            all_data.append(data)
    
    if not all_data:
        print("\n❌ No data processed!")
        sys.exit(1)
    
    # Combine all countries
    print(f"\n{'='*70}")
    print("📊 COMBINING DATA FROM ALL COUNTRIES")
    print(f"{'='*70}")
    
    df_combined = pd.concat(all_data, ignore_index=True)
    print(f"✅ Combined dataset: {len(df_combined):,} samples")
    
    # Separate features and labels
    X = df_combined.drop('etiqueta', axis=1)
    y = df_combined['etiqueta']
    
    # Apply SMOTE
    if not args.no_smote:
        print(f"\n{'='*70}")
        print("⚖️  APPLYING SMOTE")
        print(f"{'='*70}")
        balancer = DataBalancer(
            strategy=SMOTE_STRATEGY,
            k_neighbors=SMOTE_K_NEIGHBORS,
            random_state=RANDOM_SEED
        )
        X, y = balancer.intelligent_smote(X, y, verbose=True)
    
    # Train model
    print(f"\n{'='*70}")
    print("🌲 TRAINING MODEL")
    print(f"{'='*70}")
    
    trainer = ModelTrainer(random_state=RANDOM_SEED)
    
    model_params = {'n_estimators': RF_N_ESTIMATORS}
    model_path = TRAINED_MODELS_DIR / 'crop_classifier_rf.joblib'
    
    model, data_splits = trainer.train_full_pipeline(
        X, y,
        test_size=TEST_SIZE,
        model_params=model_params,
        save_path=str(model_path)
    )
    
    # Evaluate
    print(f"\n{'='*70}")
    print("📊 EVALUATION")
    print(f"{'='*70}")
    
    evaluator = ModelEvaluator()
    y_test_pred = trainer.predict(data_splits['X_test'])
    evaluator.evaluate_full(data_splits['y_test'], y_test_pred)
    
    print(f"\n✅ COMPLETED! Model saved to: {model_path}")


if __name__ == "__main__":
    main()
