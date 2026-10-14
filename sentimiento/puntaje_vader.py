"""
Calculo de polaridad de sentimiento mediante VADER (SentimentIntensityAnalyzer).
Genera puntuaciones continuas normalizadas en el intervalo [-1.0, 1.0].
"""

import polars as pl
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analizador = SentimentIntensityAnalyzer()


def puntaje_vader(texto: str) -> float:
    """Calcula la metrica 'compound' de polaridad para el texto proporcionado."""
    return _analizador.polarity_scores(texto)["compound"]


def agregar_vader(datos: pl.DataFrame) -> pl.DataFrame:
    """Agrega la columna 'puntaje_vader' al DataFrame de resenas."""
    puntajes = [puntaje_vader(texto) for texto in datos["texto"].to_list()]
    return datos.with_columns(
        pl.Series("puntaje_vader", puntajes, dtype=pl.Float32)
    )
