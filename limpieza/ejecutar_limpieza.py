"""
Ejecucion integral del pipeline de limpieza y consistencia de datos para negocios, resenas y usuarios.
"""

from config_limpieza import CIUDADES
from limpiar_negocios import limpiar_negocios
from limpiar_resenas import limpiar_resenas
from limpiar_usuarios import limpiar_usuarios
from sincronizar_integridad import sincronizar_integridad


def main():
    for ciudad in CIUDADES:
        limpiar_negocios(ciudad)
        limpiar_resenas(ciudad)
        limpiar_usuarios(ciudad)
        # Garantizar consistencia e integridad referencial cruzada entre tablas
        sincronizar_integridad(ciudad)


if __name__ == "__main__":
    main()
