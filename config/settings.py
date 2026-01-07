"""
Global settings and configuration for the crop classification project.
"""

# Target crops common across all countries (19 crops)
TARGET_CROPS = [
    'Spring wheat',
    'Winter wheat', 
    'Winter barley',
    'Spring barley',
    'Rye',
    'Oats',
    'Maize',
    'Potatoes',
    'Sugar beet',
    'Sunflower',
    'Rapeseed',
    'Peas',
    'Beans',
    'Soybean',
    'Permanent grassland',
    'Temporary grassland',
    'Fallow land',
    'Other cereals',
    'Mixed cereals'
]

# Countries in the dataset
COUNTRIES = ['Estonia', 'Latvia', 'Portugal']

# Data processing parameters
CHUNK_SIZE = 500  # Number of rows to process at a time
MEMORIA_LIMITE = 70  # Memory usage limit percentage

# Sentinel-2 spectral bands (13 bands)
SPECTRAL_BANDS = [
    'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 
    'B7', 'B8', 'B8A', 'B9', 'B11', 'B12', 'CLD'
]

# Model training parameters
RANDOM_SEED = 42
TEST_SIZE = 0.2
N_JOBS = -1  # Use all available cores

# SMOTE parameters
SMOTE_STRATEGY = 'auto'
SMOTE_K_NEIGHBORS = 5

# RandomForest parameters
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = None
RF_MIN_SAMPLES_SPLIT = 2
RF_MIN_SAMPLES_LEAF = 1
