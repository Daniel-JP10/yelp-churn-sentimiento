"""
Filtrado del dataset de negocios (business.json) por ciudad y estado.
Primer paso del pipeline en cascada para delimitar el alcance geografico del estudio.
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

# Atributos requeridos para analisis y trazabilidad del negocio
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
    """Filtra los registros de negocios por ciudad y estado, exportando a formato Parquet."""

    # Lectura perezosa (lazy evaluation) para optimizar memoria
    lf = pl.scan_ndjson(BUSINESS_PATH)

    filtered = (
        lf.filter((pl.col("city") == city) & (pl.col("state") == state))
        .select(COLUMNS)
    )

    # Procesamiento por streaming para reducir consumo de RAM
    df = filtered.collect(streaming=True)

    output_path = PROCESSED_DIR / output_name
    df.write_parquet(output_path)

    print(f"{city}, {state}: {df.height} negocios guardados en {output_path}")
    return df


if __name__ == "__main__":
    filter_business(CITY_TRAIN, STATE_TRAIN, "business_philadelphia.parquet")
    filter_business(CITY_TEST, STATE_TEST, "business_tampa.parquet")
