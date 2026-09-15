"""
Corre el pipeline completo en el orden correcto: negocios, luego
reseñas, luego usuarios. Cada paso depende del anterior, por eso
el orden importa.

Uso: python run_pipeline.py
"""

from config import CITY_TRAIN, STATE_TRAIN, CITY_TEST, STATE_TEST
from filter_business import filter_business
from filter_reviews import filter_reviews
from filter_users import filter_users


def main():
    print("== Paso 1: negocios ==")
    filter_business(CITY_TRAIN, STATE_TRAIN, "business_philadelphia.parquet")
    filter_business(CITY_TEST, STATE_TEST, "business_tampa.parquet")

    print("\n== Paso 2: reseñas ==")
    filter_reviews("business_philadelphia.parquet", "review_philadelphia.parquet")
    filter_reviews("business_tampa.parquet", "review_tampa.parquet")

    print("\n== Paso 3: usuarios ==")
    filter_users("review_philadelphia.parquet", "user_philadelphia.parquet")
    filter_users("review_tampa.parquet", "user_tampa.parquet")

    print("\nPipeline terminado. Archivos filtrados en data/processed/")


if __name__ == "__main__":
    main()
