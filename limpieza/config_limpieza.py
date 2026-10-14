"""
Configuracion y parametros para la limpieza y preparacion de datos.
"""

from pathlib import Path

# Resolucion del directorio base del proyecto y rutas de datos
_RAIZ = Path(__file__).resolve().parent.parent

DIR_ENTRADA = _RAIZ / "data" / "processed"
DIR_SALIDA = DIR_ENTRADA / "limpio"
DIR_SALIDA.mkdir(parents=True, exist_ok=True)

CIUDADES = ["philadelphia", "tampa"]

# Umbrales de calidad y filtrado de datos
MIN_RESENAS_USUARIO = 3
MIN_CARACTERES_RESENA = 15
IDIOMA_ESPERADO = "en"
