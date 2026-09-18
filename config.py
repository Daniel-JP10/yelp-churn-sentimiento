"""
Configuracion central del pipeline de filtrado del Yelp Open Dataset .
"""

from pathlib import Path

# Carpeta donde estan los json originales descargados de Yelp
RAW_DIR = Path("data")

# Carpeta donde se guardan los archivos ya filtrados, en formato parquet
PROCESSED_DIR = RAW_DIR / "processed"
PROCESSED_DIR.mkdir(parents     =True, exist_ok=True)

# Archivos originales de Yelp, tal como vienen del dataset
BUSINESS_PATH = RAW_DIR / "yelp_academic_dataset_business.json"
REVIEW_PATH = RAW_DIR / "yelp_academic_dataset_review.json"
USER_PATH = RAW_DIR / "yelp_academic_dataset_user.json"

# Ciudad nucleo, usada para entrenar y validar el modelo
CITY_TRAIN = "Philadelphia"
STATE_TRAIN = "PA"

# Ciudad de prueba externa, usada solo para evaluar generalizacion
# Cambia estos dos valores si al final usas Nashville en vez de Tampa
CITY_TEST = "Tampa"
STATE_TEST = "FL"
