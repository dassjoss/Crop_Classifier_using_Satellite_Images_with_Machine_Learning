#!/usr/bin/env python3
"""
Script 03: Train classification model
Usage: python 03_train_model.py <features_file> --output <model_file>
"""

import sys
import argparse
from pathlib import Path
import joblib
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.trainer import ModelTrainer
from src.models.balancer import DataBalancer
from src.models.evaluator import ModelEvaluator
from config.settings import (
    RANDOM_SEED, TEST_SIZE, RF_N_ESTIMATORS, 
    RF_MAX_DEPTH, SMOTE_STRATEGY, SMOTE_K_NEIGHBORS
)
from config.paths import TRAINED_MODELS_DIR


def main():
    parser = argparse.ArgumentParser(
        description='Train crop classification model'
    )
    parser.add_argument(
        'features_file',
        type=str,
        help='Path to extracted features file (joblib format)'
    )
    parser.add_argument(
        '--output',
        '-o',
        type=str,
        required=True,
        help='Path to save trained model'
    )
    parser.add_argument(
        '--apply-smote',
        action='store_true',
        help='Apply SMOTE for class balancing'
    )
    parser.add_argument(
        '--test-size',
        type=float,
        default=TEST_SIZE,
        help=f'Test set proportion (default: {TEST_SIZE})'
    )
    parser.add_argument(
        '--n-estimators',
        type=int,
        default=RF_N_ESTIMATORS,
        help=f'Number of trees in RandomForest (default: {RF_N_ESTIMATORS})'
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print("🎯 MODEL TRAINING")
    print("="*70)
    print(f"Features file: {args.features_file}")
    print(f"Model output:  {args.output}")
    print(f"Apply SMOTE:   {args.apply_smote}")
    print(f"Test size:     {args.test_size}")
    print()
    
    # Load features
    print("📂 Loading features...")
    df = joblib.load(args.features_file)
    print(f"✅ Loaded {len(df):,} samples")
    
    # Separate features and labels
    X = df.drop('etiqueta', axis=1)
    y = df['etiqueta']
    
    print(f"\n📊 Dataset info:")
    print(f"   Features: {X.shape[1]}")
    print(f"   Classes:  {y.nunique()}")
    print(f"   Samples:  {len(X):,}")
    
    # Apply SMOTE if requested
    if args.apply_smote:
        print(f"\n{'='*70}")
        print("⚖️  APPLYING SMOTE")
        print(f"{'='*70}")
        balancer = DataBalancer(
            strategy=SMOTE_STRATEGY,
            k_neighbors=SMOTE_K_NEIGHBORS,
            random_state=RANDOM_SEED
        )
        X, y = balancer.apply_smote(X, y, verbose=True)
    
    # Train model
    print(f"\n{'='*70}")
    print("🌲 TRAINING RANDOM FOREST")
    print(f"{'='*70}")
    
    trainer = ModelTrainer(
        model_type='random_forest',
        random_state=RANDOM_SEED,
        n_jobs=-1
    )
    
    model_params = {
        'n_estimators': args.n_estimators,
        'max_depth': RF_MAX_DEPTH
    }
    
    model, data_splits = trainer.train_full_pipeline(
        X, y,
        test_size=args.test_size,
        model_params=model_params,
        save_path=args.output
    )
    
    # Evaluate model
    print(f"\n{'='*70}")
    print("📊 MODEL EVALUATION")
    print(f"{'='*70}")
    
    evaluator = ModelEvaluator()
    
    # Training set evaluation
    print("\n🎯 TRAINING SET:")
    y_train_pred = trainer.predict(data_splits['X_train'])
    evaluator.evaluate(data_splits['y_train'], y_train_pred, verbose=True)
    
    # Test set evaluation
    print("\n🎯 TEST SET:")
    y_test_pred = trainer.predict(data_splits['X_test'])
    evaluator.evaluate(data_splits['y_test'], y_test_pred, verbose=True)
    
    # Feature importance
    trainer.get_feature_importance(top_n=13)
    
    print(f"\n{'='*70}")
    print("✅ TRAINING COMPLETED SUCCESSFULLY!")
    print(f"{'='*70}")
    print(f"Model saved to: {args.output}")


if __name__ == "__main__":
    main()
