"""
Configuracion central de rutas y parametros para el filtrado del Yelp Open Dataset.
"""

from pathlib import Path

# Directorios de datos crudos y procesados
RAW_DIR = Path("data")

PROCESSED_DIR = RAW_DIR / "processed"
PROCESSED_DIR.mkdir(parents     =True, exist_ok=True)

# Archivos fuente del dataset de Yelp
BUSINESS_PATH = RAW_DIR / "yelp_academic_dataset_business.json"
REVIEW_PATH = RAW_DIR / "yelp_academic_dataset_review.json"
USER_PATH = RAW_DIR / "yelp_academic_dataset_user.json"

# Parametros geograficos para entrenamiento y validacion interna
CITY_TRAIN = "Philadelphia"
STATE_TRAIN = "PA"

# Parametros geograficos para evaluacion externa de generalizacion
CITY_TEST = "Tampa"
STATE_TEST = "FL"

