"""
Logica de elegibilidad de usuarios, etiquetado de fuga (churn) y particion train/val.
Todo el proceso opera estrictamente con ventanas temporales para evitar data leakage.
"""

from datetime import date
from dateutil.relativedelta import relativedelta
import polars as pl

from modelo.config_modelo import (
    CORTE,
    MESES_OBSERVACION,
    MESES_PREDICCION,
    MIN_RESENAS,
    MIN_MESES,
    PCT_ENTRENAMIENTO,
    SEMILLA_PARTICION,
)


def obtener_limites_temporales(
    corte: date = CORTE,
    meses_obs: int = MESES_OBSERVACION,
    meses_pred: int = MESES_PREDICCION,
) -> dict[str, date]:
    """
    Calcula los limites exactos de las ventanas de observacion y prediccion.
    
    Observacion: [corte - meses_obs, corte)  -> [2018-01-01, 2018-12-31]
    Prediccion:  [corte, corte + meses_pred) -> [2019-01-01, 2019-12-31]
    """
    inicio_obs = corte - relativedelta(months=meses_obs)
    fin_obs = corte  # limite superior exclusivo para obs
    inicio_pred = corte
    fin_pred = corte + relativedelta(months=meses_pred)  # limite superior exclusivo para pred

    return {
        "inicio_obs": inicio_obs,
        "fin_obs": fin_obs,
        "inicio_pred": inicio_pred,
        "fin_pred": fin_pred,
    }


def identificar_usuarios_elegibles(
    df_resenas: pl.DataFrame,
    limites: dict[str, date],
    min_resenas: int = MIN_RESENAS,
    min_meses: int = MIN_MESES,
    col_fecha: str = "fecha",
) -> pl.DataFrame:
    """
    Identifica usuarios que cumplen los criterios de elegibilidad en la ventana de observacion:
    1. Al menos `min_resenas` en la ventana.
    2. Resenas distribuidas en al menos `min_meses` calendarios distintos.
    
    Retorna un DataFrame con user_id y metricas basicas de conteo en observacion.
    """
    inicio_obs = limites["inicio_obs"]
    fin_obs = limites["fin_obs"]

    # Filtrar estrictamente la ventana de observacion
    obs_df = df_resenas.filter(
        (pl.col(col_fecha).cast(pl.Date) >= inicio_obs)
        & (pl.col(col_fecha).cast(pl.Date) < fin_obs)
    )

    # Agregar por usuario: conteo de resenas y meses unicos
    elegibles = (
        obs_df.with_columns(
            pl.col(col_fecha).cast(pl.Date).dt.truncate("1mo").alias("mes_obs")
        )
        .group_by("user_id")
        .agg(
            pl.len().alias("n_resenas_obs"),
            pl.col("mes_obs").n_unique().alias("n_meses_obs"),
        )
        .filter(
            (pl.col("n_resenas_obs") >= min_resenas)
            & (pl.col("n_meses_obs") >= min_meses)
        )
    )

    return elegibles


def calcular_etiqueta_fuga(
    df_resenas: pl.DataFrame,
    df_elegibles: pl.DataFrame,
    limites: dict[str, date],
    col_fecha: str = "fecha",
) -> pl.DataFrame:
    """
    Calcula la etiqueta binaria de fuga para los usuarios elegibles:
    fuga = 1: 0 resenas en la ventana de prediccion (cliente abandono la plataforma)
    fuga = 0: >= 1 resenas en la ventana de prediccion (cliente sigue activo)
    """
    inicio_pred = limites["inicio_pred"]
    fin_pred = limites["fin_pred"]

    # Conteo de resenas en prediccion por usuario
    pred_conteos = (
        df_resenas.filter(
            (pl.col(col_fecha).cast(pl.Date) >= inicio_pred)
            & (pl.col(col_fecha).cast(pl.Date) < fin_pred)
        )
        .group_by("user_id")
        .agg(pl.len().alias("n_resenas_pred"))
    )

    # Cruzar con elegibles y asignar etiqueta
    resultado = (
        df_elegibles.join(pred_conteos, on="user_id", how="left")
        .with_columns(
            pl.col("n_resenas_pred").fill_null(0),
        )
        .with_columns(
            pl.when(pl.col("n_resenas_pred") == 0)
            .then(1)
            .otherwise(0)
            .cast(pl.Int8)
            .alias("fuga")
        )
    )

    return resultado


def asignar_particion(
    df: pl.DataFrame,
    pct_entrenamiento: int = PCT_ENTRENAMIENTO,
    semilla: int = SEMILLA_PARTICION,
) -> pl.DataFrame:
    """
    Asigna de forma determinista la particion 'train' o 'val' segun un hash de user_id.
    Garantiza que un usuario pertenece a una sola particion y que el split es reproducible.
    """
    # Usar hash nativo de Polars
    # pl.col("user_id").hash(seed=semilla) genera UInt64, % 100 da valor en [0, 99]
    return df.with_columns(
        (pl.col("user_id").hash(seed=semilla) % 100).alias("_hash_split")
    ).with_columns(
        pl.when(pl.col("_hash_split") < pct_entrenamiento)
        .then(pl.lit("train"))
        .otherwise(pl.lit("val"))
        .alias("split")
    ).drop("_hash_split")
