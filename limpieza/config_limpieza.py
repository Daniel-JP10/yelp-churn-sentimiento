"""
Configuracion del proceso de limpieza y preparacion de datos.
"""

from pathlib import Path

# raiz del proyecto: un nivel arriba de la carpeta limpieza/
_RAIZ = Path(__file__).resolve().parent.parent

DIR_ENTRADA = _RAIZ / "data" / "processed"
DIR_SALIDA = DIR_ENTRADA / "limpio"
DIR_SALIDA.mkdir(parents=True, exist_ok=True)

CIUDADES = ["philadelphia", "tampa"]

# minimo de resenas historicas para conservar un usuario
MIN_RESENAS_USUARIO = 3

# minimo de caracteres para conservar una resena
MIN_CARACTERES_RESENA = 15

# idioma esperado en el texto de las resenas
IDIOMA_ESPERADO = "en"
