"""
Configuracion de parametros del dataset de modelado:
ventanas temporales de observacion y prediccion, umbrales de elegibilidad y prevencion de fuga de informacion (data leakage).
"""

from datetime import date
from pathlib import Path

# Directorios de datos procesados y salida del modelo
DIR_RESENAS = Path("data/processed/sentimiento")
DIR_USUARIOS = Path("data/processed/limpio")
DIR_SALIDA = Path("data/processed/modelo")

# Delimitacion geografica
CIUDAD_ENTRENAMIENTO = "philadelphia"
CIUDAD_PRUEBA = "tampa"

# Definicion de ventanas temporales (corte al primer dia del mes)
CORTE = date(2019, 1, 1)
MESES_OBSERVACION = 12
MESES_PREDICCION = 12

# Criterios de elegibilidad evaluados exclusivamente dentro de la ventana de observacion
MIN_RESENAS = 3
MIN_MESES = 2

# Limite temporal superior del dataset fuente
FIN_DATOS = date(2022, 1, 19)

# Particion determinista para Filadelfia (entrenamiento / validacion interna)
PCT_ENTRENAMIENTO = 80
SEMILLA_PARTICION = 7

# Control de Data Leakage: atributos acumulativos a nivel usuario calculados con horizonte posterior al corte
COLUMNAS_PROHIBIDAS_USER = [
    "review_count",
    "useful",
    "funny",
    "cool",
    "fans",
    "average_stars",
    "anios_elite",
]

# Garantizar independencia geografica entre entrenamiento y conjunto de prueba
EXCLUIR_SOLAPADOS_TEST = True
