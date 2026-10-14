"""
Limpieza y transformacion de registros de negocios:
eliminacion de duplicados por identificador unico y estructuracion de categorias.
"""

import polars as pl

from config_limpieza import DIR_ENTRADA, DIR_SALIDA, CIUDADES


def limpiar_negocios(ciudad: str) -> pl.DataFrame:
    """Elimina duplicados y parsea categorias de negocios para la ciudad indicada."""
    ruta_entrada = DIR_ENTRADA / f"business_{ciudad}.parquet"
    datos = pl.read_parquet(ruta_entrada)

    datos = datos.unique(subset="business_id")

    datos = datos.with_columns(
        pl.col("categories").str.split(", ").alias("categorias")
    )

    ruta_salida = DIR_SALIDA / f"business_{ciudad}_limpio.parquet"
    datos.write_parquet(ruta_salida)
    print(f"{ciudad}: {datos.height} negocios limpios en {ruta_salida}")
    return datos


if __name__ == "__main__":
    for ciudad in CIUDADES:
        limpiar_negocios(ciudad)
