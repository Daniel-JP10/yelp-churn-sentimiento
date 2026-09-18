"""
Corre la limpieza completa: negocios, resenas y usuarios.
Uso: python limpieza/ejecutar_limpieza.py, desde la raiz del repo.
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
        # las tres funciones anteriores filtran cada tabla por separado,
        # este paso deja resenas y usuarios mutuamente consistentes
        sincronizar_integridad(ciudad)


if __name__ == "__main__":
    main()
