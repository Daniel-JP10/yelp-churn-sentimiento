"""
Filtrado del dataset de resenas (review.json) basado en los negocios previamente seleccionados.
Segundo paso del pipeline en cascada.
"""

import polars as pl

from config import REVIEW_PATH, PROCESSED_DIR

# Atributos requeridos para calculo de sentimiento y caracteristicas temporales
COLUMNS = [
    "review_id",
    "user_id",
    "business_id",
    "stars",
    "text",
    "date",
    "useful",
]


def filter_reviews(business_parquet: str, output_name: str) -> pl.DataFrame:
    """Filtra resenas correspondientes a negocios de la region y las exporta a Parquet."""

    # Identificadores de negocios validos para la region
    business_ids = pl.read_parquet(PROCESSED_DIR / business_parquet).select(
        "business_id"
    )

    lf = pl.scan_ndjson(REVIEW_PATH)

    # Filtrado por join interno contra los negocios de la ciudad objetivo
    filtered = (
        lf.join(business_ids.lazy(), on="business_id", how="inner")
        .select(COLUMNS)
    )

    df = filtered.collect(streaming=True)

    output_path = PROCESSED_DIR / output_name
    df.write_parquet(output_path)

    print(f"{output_name}: {df.height} reseñas guardadas en {output_path}")
    return df


if __name__ == "__main__":
    filter_reviews("business_philadelphia.parquet", "review_philadelphia.parquet")
    filter_reviews("business_tampa.parquet", "review_tampa.parquet")
