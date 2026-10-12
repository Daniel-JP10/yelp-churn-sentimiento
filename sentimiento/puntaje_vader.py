"""
Puntaje de sentimiento con VADER, entre -1 y 1.
Funciona en CPU y es rapido, por eso se usa tambien en la pagina web.
"""

import polars as pl
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analizador = SentimentIntensityAnalyzer()


def puntaje_vader(texto: str) -> float:
    # compound resume el tono total del texto
    return _analizador.polarity_scores(texto)["compound"]


def agregar_vader(datos: pl.DataFrame) -> pl.DataFrame:
    puntajes = [puntaje_vader(texto) for texto in datos["texto"].to_list()]
    return datos.with_columns(
        pl.Series("puntaje_vader", puntajes, dtype=pl.Float32)
    )
