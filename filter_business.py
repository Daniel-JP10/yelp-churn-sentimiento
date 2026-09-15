"""
Paso 1 del pipeline: filtrar business.json por ciudad.

Este es el punto de partida porque el archivo de negocios es el unico
que tiene el campo 'city'. De aqui sale la lista de business_id que
despues se usa para filtrar reviews, y de reviews sale la lista de
user_id que se usa para filtrar users. Es un filtro en cascada.
"""

import polars as pl

from config import (
    BUSINESS_PATH,
    PROCESSED_DIR,
    CITY_TRAIN,
    STATE_TRAIN,
    CITY_TEST,
    STATE_TEST,
)

# Columnas que realmente vamos a necesitar mas adelante.
# No trae todo el json completo, solo lo util para el proyecto.
COLUMNS = [
    "business_id",
    "name",
    "city",
    "state",
    "stars",
    "review_count",
    "categories",
    "is_open",
]


def filter_business(city: str, state: str, output_name: str) -> pl.DataFrame:
    """Filtra el business.json original por ciudad y estado, y lo guarda en parquet."""

    # scan_ndjson no carga el archivo en memoria, arma un plan de lectura perezoso
    lf = pl.scan_ndjson(BUSINESS_PATH)

    filtered = (
        lf.filter((pl.col("city") == city) & (pl.col("state") == state))
        .select(COLUMNS)
    )

    # collect ejecuta el plan. streaming=True permite procesar el archivo
    # por partes, sin necesitar toda la memoria RAM de una sola vez
    df = filtered.collect(streaming=True)

    output_path = PROCESSED_DIR / output_name
    df.write_parquet(output_path)

    print(f"{city}, {state}: {df.height} negocios guardados en {output_path}")
    return df


if __name__ == "__main__":
    filter_business(CITY_TRAIN, STATE_TRAIN, "business_philadelphia.parquet")
    filter_business(CITY_TEST, STATE_TEST, "business_tampa.parquet")
