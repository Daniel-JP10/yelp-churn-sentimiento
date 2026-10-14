"""
Limpieza y normalizacion de resenas:
conversion temporal, sanitizacion textual, deduplicacion y filtrado linguistico.
"""

import polars as pl
import py3langid as langid

from config_limpieza import (
    DIR_ENTRADA,
    DIR_SALIDA,
    CIUDADES,
    MIN_CARACTERES_RESENA,
    IDIOMA_ESPERADO,
)


def detectar_idioma(texto: str) -> str:
    """Clasifica el idioma predominante de un texto; retorna 'desconocido' si esta vacio."""
    if texto is None or texto.strip() == "":
        return "desconocido"
    idioma, _ = langid.classify(texto)
    return idioma


def limpiar_resenas(ciudad: str) -> pl.DataFrame:
    """Aplica filtros de calidad, longitud y lenguaje a las resenas de la ciudad."""
    ruta_entrada = DIR_ENTRADA / f"review_{ciudad}.parquet"
    datos = pl.read_parquet(ruta_entrada)

    datos = datos.unique(subset="review_id")

    datos = datos.with_columns(
        pl.col("date").str.to_datetime("%Y-%m-%d %H:%M:%S").cast(pl.Date).alias("fecha"),
        pl.col("text").str.strip_chars().str.replace_all(r"\s+", " ").alias("texto"),
    )

    datos = datos.filter(pl.col("texto").str.len_chars() >= MIN_CARACTERES_RESENA)

    # Inferencia de idioma por registro para asegurar consistencia linguisticamente
    datos = datos.with_columns(
        pl.col("texto").map_elements(detectar_idioma, return_dtype=pl.String).alias("idioma")
    )

    datos = datos.filter(pl.col("idioma") == IDIOMA_ESPERADO)

    datos = datos.drop(["date", "text"])

    ruta_salida = DIR_SALIDA / f"review_{ciudad}_limpio.parquet"
    datos.write_parquet(ruta_salida)
    print(f"{ciudad}: {datos.height} resenas limpias en {ruta_salida}")
    return datos


if __name__ == "__main__":
    for ciudad in CIUDADES:
        limpiar_resenas(ciudad)
