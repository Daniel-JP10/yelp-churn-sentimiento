"""
Configuracion de inferencia y extraccion de caracteristicas de sentimiento (BERT y VADER).
"""

import os
from pathlib import Path

# Directorios de entrada, salida y persistencia de checkpoints parciales
DIR_ENTRADA = Path("data/processed/limpio")
DIR_SALIDA = Path("data/processed/sentimiento")
DIR_PARCIALES = DIR_SALIDA / "parciales"

CIUDADES = ["philadelphia", "tampa"]

# Modelo preentrenado de clasificacion de estrellas (1-5) a partir de texto
MODELO_BERT = os.environ.get(
    "MODELO_BERT", "nlptown/bert-base-multilingual-uncased-sentiment"
)

# Parametros de tokenizacion y procesamiento por lotes (batch inference)
LARGO_MAX = 256
TAM_LOTE = 32
TAM_PARCIAL = 20000

# Muestreo estratificado de usuarios y optimizacion de inferencia en CPU
FRACCION_USUARIOS = 0.10
USAR_CUANTIZACION = True
