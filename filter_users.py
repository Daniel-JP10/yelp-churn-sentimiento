"""
Paso 3 del pipeline: filtrar user.json usando los user_id
que quedaron en las reviews ya filtradas del paso anterior.

Este archivo aporta datos que no se pueden calcular solo con las
reviews, como la fecha de creacion de la cuenta o el estatus elite.
"""

import polars as pl

from config import USER_PATH, PROCESSED_DIR

COLUMNS = [
    "user_id",
    "review_count",
    "yelping_since",
    "useful",
    "funny",
    "cool",
    "elite",
    "fans",
    "average_stars",
]


def filter_users(review_parquet: str, output_name: str) -> pl.DataFrame:
    """Filtra los usuarios que aparecen en las reseñas de una ciudad especifica."""

    # unique() evita duplicar el join si un usuario dejo varias reseñas
    user_ids = (
        pl.read_parquet(PROCESSED_DIR / review_parquet)
        .select("user_id")
        .unique()
    )

    lf = pl.scan_ndjson(USER_PATH)

    filtered = (
        lf.join(user_ids.lazy(), on="user_id", how="inner")
        .select(COLUMNS)
    )

    df = filtered.collect(streaming=True)

    output_path = PROCESSED_DIR / output_name
    df.write_parquet(output_path)

    print(f"{output_name}: {df.height} usuarios guardados en {output_path}")
    return df


if __name__ == "__main__":
    filter_users("review_philadelphia.parquet", "user_philadelphia.parquet")
    filter_users("review_tampa.parquet", "user_tampa.parquet")
