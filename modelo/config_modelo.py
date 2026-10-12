"""
Parametros de la tabla del modelo: ventanas temporales, elegibilidad, particion y rutas.
"""

from datetime import date
from pathlib import Path

# Rutas de entrada y salida
DIR_RESENAS = Path("data/processed/sentimiento")
DIR_USUARIOS = Path("data/processed/limpio")
DIR_SALIDA = Path("data/processed/modelo")

# Definicion de ciudades
CIUDAD_ENTRENAMIENTO = "philadelphia"
CIUDAD_PRUEBA = "tampa"

# Ventanas temporales (el corte debe ser el dia 1 de un mes)
CORTE = date(2019, 1, 1)
MESES_OBSERVACION = 12  # 2018-01-01 a 2018-12-31
MESES_PREDICCION = 12   # 2019-01-01 a 2019-12-31

# Criterio de elegibilidad (evaluado exclusivamente en la ventana de observacion)
MIN_RESENAS = 3
MIN_MESES = 2

# Limite temporal del dataset de Yelp
FIN_DATOS = date(2022, 1, 19)

# Particion de Filadelfia (train / val)
PCT_ENTRENAMIENTO = 80
SEMILLA_PARTICION = 7

# Control estricto de Data Leakage:
# Campos agregados de user_limpio calculados al final del dataset (2022) que no deben usarse
COLUMNAS_PROHIBIDAS_USER = [
    "review_count",
    "useful",
    "funny",
    "cool",
    "fans",
    "average_stars",
    "anios_elite",
]

# Excluir usuarios presentes en ambas ciudades para garantizar independencia geografica en test
EXCLUIR_SOLAPADOS_TEST = True
