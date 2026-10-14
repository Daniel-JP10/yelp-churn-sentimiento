"""
Sincronizacion de integridad referencial entre tablas de resenas y usuarios:
garantiza consistencia bidireccional conservando unicamente relaciones validas entre ambas entidades.

Criterios de consistencia:
1. Las resenas deben corresponder a usuarios presentes en la tabla limpia de usuarios.
2. Los usuarios deben poseer al menos una resena valida tras aplicar el filtrado previo.
"""

import polars as pl

from config_limpieza import DIR_SALIDA, CIUDADES


def sincronizar_integridad(ciudad: str) -> None:
    """Aplica el filtrado de consistencia cruzada entre resenas y usuarios para la ciudad dada."""
    ruta_resenas = DIR_SALIDA / f"review_{ciudad}_limpio.parquet"
    ruta_usuarios = DIR_SALIDA / f"user_{ciudad}_limpio.parquet"

    resenas = pl.read_parquet(ruta_resenas)
    usuarios = pl.read_parquet(ruta_usuarios)

    resenas_antes = resenas.height
    usuarios_antes = usuarios.height

    ids_usuarios = set(usuarios["user_id"])
    resenas = resenas.filter(pl.col("user_id").is_in(ids_usuarios))

    ids_usuarios_con_resena = set(resenas["user_id"])
    usuarios = usuarios.filter(pl.col("user_id").is_in(ids_usuarios_con_resena))

    resenas.write_parquet(ruta_resenas)
    usuarios.write_parquet(ruta_usuarios)

    print(
        f"{ciudad}: resenas {resenas_antes} -> {resenas.height}, "
        f"usuarios {usuarios_antes} -> {usuarios.height}"
    )


if __name__ == "__main__":
    for ciudad in CIUDADES:
        sincronizar_integridad(ciudad)
