"""
Centralized path configuration for the project.
"""

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
BACKUP_DIR = DATA_DIR / 'backups'

# Model directories
MODELS_DIR = PROJECT_ROOT / 'models'
TRAINED_MODELS_DIR = MODELS_DIR / 'trained'
CHECKPOINTS_DIR = MODELS_DIR / 'checkpoints'

# Notebook directory
NOTEBOOKS_DIR = PROJECT_ROOT / 'notebooks'

# Create directories if they don't exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, BACKUP_DIR, 
                  TRAINED_MODELS_DIR, CHECKPOINTS_DIR, NOTEBOOKS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
