"""
Configuracion del calculo de sentimiento.
"""

import os
from pathlib import Path

DIR_ENTRADA = Path("data/processed/limpio")
DIR_SALIDA = Path("data/processed/sentimiento")
DIR_PARCIALES = DIR_SALIDA / "parciales"

CIUDADES = ["philadelphia", "tampa"]

# modelo que predice de 1 a 5 estrellas a partir del texto
MODELO_BERT = os.environ.get(
    "MODELO_BERT", "nlptown/bert-base-multilingual-uncased-sentiment"
)

# tokens maximos por resena, el resto del texto se corta
LARGO_MAX = 256

# resenas por lote en la inferencia
TAM_LOTE = 32

# resenas por archivo parcial, permite retomar si se corta
TAM_PARCIAL = 20000

# fraccion de usuarios a procesar, 1.0 son todos
FRACCION_USUARIOS = 0.10

# cuantizacion dinamica, acelera la CPU y se ignora con GPU
USAR_CUANTIZACION = True
