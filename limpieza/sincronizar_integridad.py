"""
Sincroniza reseñas y usuarios limpios para que ambas tablas
queden mutuamente consistentes.

Se ejecuta despues de limpiar_negocios, limpiar_resenas y limpiar_usuarios,
porque esos tres corren de forma independiente y no se avisan entre si
cuando descartan filas.

Regla de sincronizacion, en un solo paso:
1. una resena solo se conserva si su user_id existe en usuarios limpios.
2. un usuario solo se conserva si tiene al menos una resena valida
   despues del paso anterior.
"""

import polars as pl

from config_limpieza import DIR_SALIDA, CIUDADES


def sincronizar_integridad(ciudad: str) -> None:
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
