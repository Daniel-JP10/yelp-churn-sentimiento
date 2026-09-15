"""
Paso 2 del pipeline: filtrar review.json usando los business_id
que ya quedaron guardados en el paso anterior.

"""

import polars as pl

from config import REVIEW_PATH, PROCESSED_DIR

# Columnas necesarias para el score de sentimiento y las ventanas
# de observacion y prediccion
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
    """Filtra las reseñas que pertenecen a los negocios de una ciudad especifica."""

    # ids de negocios de la ciudad, ya filtrados en el paso 1
    business_ids = pl.read_parquet(PROCESSED_DIR / business_parquet).select(
        "business_id"
    )

    lf = pl.scan_ndjson(REVIEW_PATH)

    # el join filtra: solo se quedan las reviews cuyo business_id
    # esta en la lista de negocios de la ciudad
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
