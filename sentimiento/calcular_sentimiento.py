"""
Calcula puntaje_vader y estrellas_bert por resena sobre las mismas
filas, y guarda el resultado en data/processed/sentimiento.

Uso, desde la raiz del repo:
  python sentimiento/calcular_sentimiento.py
  python sentimiento/calcular_sentimiento.py --ciudad tampa --limite 200
"""

import argparse

import polars as pl

from config_sentimiento import (
    CIUDADES,
    DIR_ENTRADA,
    DIR_SALIDA,
    FRACCION_USUARIOS,
)
from puntaje_bert import agregar_bert
from puntaje_vader import agregar_vader


def elegir_usuarios(datos: pl.DataFrame, fraccion: float) -> pl.DataFrame:
    # seleccion fija por usuario, conserva todo su historial
    if fraccion >= 1.0:
        return datos
    corte = int(fraccion * 1000)
    return datos.filter(pl.col("user_id").hash(seed=42) % 1000 < corte)


def calcular(ciudad: str, limite: int | None = None) -> pl.DataFrame:
    DIR_SALIDA.mkdir(parents=True, exist_ok=True)

    datos = pl.read_parquet(DIR_ENTRADA / f"review_{ciudad}_limpio.parquet")
    datos = elegir_usuarios(datos, FRACCION_USUARIOS).sort("review_id")

    # la prueba usa pocas filas y no guarda parciales
    if limite:
        datos = datos.head(limite)

    datos = agregar_vader(datos)
    datos = agregar_bert(datos, ciudad, usar_parciales=limite is None)

    sufijo = "_prueba" if limite else ""
    ruta = DIR_SALIDA / f"review_{ciudad}_sentimiento{sufijo}.parquet"
    datos.write_parquet(ruta)

    correlacion = datos.select(pl.corr("puntaje_vader", "estrellas_bert")).item()
    print(f"{ciudad}: {datos.height} resenas guardadas en {ruta}")
    print(f"  nulos bert: {datos['estrellas_bert'].null_count()}")
    print(f"  correlacion vader y bert: {correlacion:.3f}")
    return datos


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ciudad", choices=CIUDADES, default=None)
    parser.add_argument("--limite", type=int, default=None)
    args = parser.parse_args()

    for ciudad in [args.ciudad] if args.ciudad else CIUDADES:
        calcular(ciudad, args.limite)
