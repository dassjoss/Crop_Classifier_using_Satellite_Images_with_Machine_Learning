# 🌾 Crop Classification using Satellite Images with Machine Learning

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Proyecto de clasificación de cultivos agrícolas usando datos de sensores remotos Sentinel-2 de múltiples países europeos (Estonia, Latvia, Portugal). Implementa procesamiento modular de datos espectrales y entrenamiento de modelos de machine learning.

## 📋 Tabla de Contenidos

- [Características](#-características)
- [Estructura del Proyecto](#-estructura-del-proyecto)
- [Requisitos](#-requisitos)
- [Instalación](#-instalación)
- [Uso Rápido](#-uso-rápido)
- [Scripts Disponibles](#-scripts-disponibles)
- [Módulos Principales](#-módulos-principales)
- [Notebooks](#-notebooks)
- [Configuración](#️-configuración)
- [Datos](#-datos)
- [Contribuir](#-contribuir)

## ✨ Características

- 🛰️ **Procesamiento de datos Sentinel-2**: Extracción de 13 bandas espectrales
- 🌍 **Multi-país**: Soporte para Estonia, Latvia y Portugal
- 💾 **Gestión eficiente de memoria**: Procesamiento por chunks con monitoreo
- ⏯️ **Pausa/Reanudación**: Sistema de checkpoints para procesos largos
- ⚖️ **Balanceo de clases**: SMOTE inteligente para datasets desbalanceados
- 🌲 **RandomForest optimizado**: Clasificación multi-clase con 19 cultivos
- 📊 **Visualización**: Gráficos espectrales y geoespaciales
- 🔧 **Modular y extensible**: Arquitectura limpia y bien organizada

## 📁 Estructura del Proyecto

```
crop_classification/
│
├── config/                      # Configuración global
│   ├── settings.py              # Parámetros y constantes
│   └── paths.py                 # Rutas centralizadas
│
├── data/                        # Datos del proyecto
│   ├── raw/                     # Parquet/CSV/GeoJSON originales
│   ├── processed/               # Datos procesados
│   └── backups/                 # Backups de procesamiento
│
├── notebooks/                   # Jupyter notebooks
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_data_visualization.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_model_evaluation.ipynb
│
├── src/                         # Código fuente modular
│   ├── data/                    # Módulos de datos
│   │   ├── loader.py            # Carga de archivos
│   │   ├── converter.py         # Conversión de formatos
│   │   └── preprocessor.py      # Limpieza y filtrado
│   │
│   ├── features/                # Extracción de características
│   │   ├── extractor.py         # Bandas espectrales
│   │   └── temporal_aggregator.py
│   │
│   ├── models/                  # Entrenamiento y evaluación
│   │   ├── trainer.py           # Entrenamiento de modelos
│   │   ├── balancer.py          # Balanceo con SMOTE
│   │   └── evaluator.py         # Métricas y evaluación
│   │
│   ├── utils/                   # Utilidades
│   │   ├── memory_manager.py    # Gestión de memoria
│   │   ├── progress_tracker.py  # Pausa/reanudación
│   │   └── logger.py            # Sistema de logs
│   │
│   └── visualization/           # Visualización
│       ├── geospatial.py        # Mapas y geometrías
│       └── spectral_plots.py    # Gráficos espectrales
│
├── scripts/                     # Scripts ejecutables
│   ├── 01_convert_parquet_to_csv.py
│   ├── 02_extract_features.py
│   ├── 03_train_model.py
│   └── 04_train_resumable.py
│
├── models/                      # Modelos entrenados
│   ├── trained/                 # Modelos finales
│   └── checkpoints/             # Puntos de control
│
├── requirements.txt             # Dependencias Python
├── .gitignore                   # Archivos ignorados por Git
└── README.md                    # Este archivo
```

## 🔧 Requisitos

- Python 3.8 o superior
- 8GB RAM mínimo (16GB recomendado)
- 10GB espacio en disco para datos

### Dependencias principales

- pandas, numpy
- scikit-learn, imbalanced-learn
- geopandas
- pyarrow (para Parquet)
- matplotlib, seaborn
- tqdm, psutil

## 📦 Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/tu-usuario/Crop_Classifier_using_Satellite_Images_with_Machine_Learning.git
cd Crop_Classifier_using_Satellite_Images_with_Machine_Learning
```

### 2. Crear entorno virtual (recomendado)

```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

## 🚀 Uso Rápido

### Pipeline completo en 3 pasos

```bash
# 1. Convertir Parquet a CSV (si es necesario)
python scripts/01_convert_parquet_to_csv.py data/raw/Estonia.parquet

# 2. Extraer características espectrales
python scripts/02_extract_features.py data/raw/Estonia.csv \
    --output data/backups/features_estonia.joblib

# 3. Entrenar modelo
python scripts/03_train_model.py data/backups/features_estonia.joblib \
    --output models/trained/crop_classifier.joblib \
    --apply-smote
```

### Uso con pausa/reanudación

```bash
# Para procesar múltiples países con capacidad de pausar
python scripts/04_train_resumable.py

# Controles durante ejecución:
# - Presiona 'p' + Enter: Pausar
# - Presiona 'r' + Enter: Reanudar
# - Presiona 'q' + Enter: Salir guardando
# - Ctrl+C: Pausa de emergencia
```

## 📜 Scripts Disponibles

### `01_convert_parquet_to_csv.py`
Convierte archivos Parquet a CSV con gestión de memoria.

```bash
python scripts/01_convert_parquet_to_csv.py <archivo.parquet> \
    --output <archivo.csv> \
    --batch-size 10000 \
    --overwrite
```

### `02_extract_features.py`
Extrae las 13 bandas espectrales de los datos satelitales.

```bash
python scripts/02_extract_features.py <archivo_datos> \
    --output <archivo_features.joblib> \
    --chunk-size 500
```

### `03_train_model.py`
Entrena un modelo RandomForest con los features extraídos.

```bash
python scripts/03_train_model.py <features.joblib> \
    --output <model.joblib> \
    --apply-smote \
    --n-estimators 100
```

### `04_train_resumable.py`
Pipeline completo con capacidad de pausa/reanudación.

```bash
# Procesar todos los países
python scripts/04_train_resumable.py

# Procesar solo un país
python scripts/04_train_resumable.py --country Estonia

# Reiniciar desde cero
python scripts/04_train_resumable.py --reset
```

## 🧩 Módulos Principales

### Datos (`src/data/`)

```python
from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor

# Cargar datos
loader = DataLoader(chunk_size=500)
df = loader.load_parquet('data/raw/Estonia.parquet')

# Preprocesar
preprocessor = DataPreprocessor(target_crops=TARGET_CROPS)
df_filtered = preprocessor.filter_by_crops(df)
```

### Features (`src/features/`)

```python
from src.features.extractor import SpectralBandExtractor

# Extraer bandas espectrales
extractor = SpectralBandExtractor(n_bands=13)
features = extractor.process_dataframe(df)
```

### Modelos (`src/models/`)

```python
from src.models.trainer import ModelTrainer
from src.models.balancer import DataBalancer

# Balancear datos
balancer = DataBalancer(strategy='auto')
X_balanced, y_balanced = balancer.apply_smote(X, y)

# Entrenar modelo
trainer = ModelTrainer(model_type='random_forest')
model, splits = trainer.train_full_pipeline(X, y)
```

### Utilidades (`src/utils/`)

```python
from src.utils.memory_manager import MemoryManager
from src.utils.progress_tracker import ProgressTracker

# Gestión de memoria
memory_mgr = MemoryManager(memory_limit=70)
memory_mgr.wait_for_memory()

# Tracking de progreso
progress = ProgressTracker('progress.json')
progress.update(current_chunk=10)
progress.save_progress()
```

## 📓 Notebooks

Los notebooks están organizados en orden lógico:

1. **01_exploratory_analysis.ipynb**: Análisis exploratorio de datos
2. **02_data_visualization.ipynb**: Visualización geoespacial y temporal
3. **03_feature_engineering.ipynb**: Ingeniería de características
4. **04_model_evaluation.ipynb**: Evaluación y métricas de modelos

## ⚙️ Configuración

Edita `config/settings.py` para personalizar:

```python
# Cultivos objetivo (19 comunes entre países)
TARGET_CROPS = [
    'Spring wheat', 'Winter wheat', 'Winter barley',
    # ... más cultivos
]

# Parámetros de procesamiento
CHUNK_SIZE = 500
MEMORIA_LIMITE = 70  # Porcentaje

# Parámetros del modelo
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = None
```

## 📊 Datos

### Estructura esperada

Coloca tus archivos de datos en `data/raw/`:

- `Estonia.parquet` / `Estonia.csv`
- `Latvia.parquet` / `Latvia.csv`
- `Portugal.parquet` / `Portugal.csv`
- Archivos GeoJSON con geometrías (opcional)

### Cultivos soportados

El proyecto identifica 19 tipos de cultivos comunes:

- Cereales: Trigo, cebada, centeno, avena, maíz
- Legumbres: Guisantes, frijoles, soja
- Tubérculos: Papas
- Industriales: Remolacha azucarera, girasol, colza
- Pastos: Permanentes y temporales
- Otros: Barbecho, frutales, viñedos

## 🤝 Contribuir

Las contribuciones son bienvenidas. Por favor:

1. Fork el proyecto
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## 📝 Licencia

Este proyecto está bajo la Licencia MIT - ver el archivo LICENSE para detalles.

## 👥 Autores

- **Tu Nombre** - *Trabajo inicial*

## 🙏 Agradecimientos

- Datos de Sentinel-2 proporcionados por ESA Copernicus
- Inspirado en el trabajo de Juanca en procesamiento de datos espectrales
- Comunidad de scikit-learn e imbalanced-learn

## 📧 Contacto

¿Preguntas o sugerencias? Abre un issue en GitHub.

---

⭐ Si este proyecto te resulta útil, ¡dale una estrella en GitHub!
