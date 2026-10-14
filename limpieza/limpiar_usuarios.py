"""
Limpieza y preparacion de perfiles de usuario:
conversion de fecha de registro, calculo de historial de estatus elite y filtrado por actividad minima.
"""

import polars as pl

from config_limpieza import (
    DIR_ENTRADA,
    DIR_SALIDA,
    CIUDADES,
    MIN_RESENAS_USUARIO,
)


def limpiar_usuarios(ciudad: str) -> pl.DataFrame:
    """Procesa perfiles de usuario y filtra cuentas con actividad menor al umbral minimo."""
    ruta_entrada = DIR_ENTRADA / f"user_{ciudad}.parquet"
    datos = pl.read_parquet(ruta_entrada)

    datos = datos.unique(subset="user_id")

    datos = datos.with_columns(
        pl.col("yelping_since").str.to_datetime("%Y-%m-%d %H:%M:%S").cast(pl.Date).alias("fecha_registro"),
        pl.when(pl.col("elite") == "")
        .then(0)
        .otherwise(pl.col("elite").str.split(",").list.len())
        .alias("anios_elite"),
    )

    datos = datos.filter(pl.col("review_count") >= MIN_RESENAS_USUARIO)

    datos = datos.drop(["yelping_since", "elite"])

    ruta_salida = DIR_SALIDA / f"user_{ciudad}_limpio.parquet"
    datos.write_parquet(ruta_salida)
    print(f"{ciudad}: {datos.height} usuarios limpios en {ruta_salida}")
    return datos


if __name__ == "__main__":
    for ciudad in CIUDADES:
        limpiar_usuarios(ciudad)
