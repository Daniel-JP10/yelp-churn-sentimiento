"""
Ingenieria de caracteristicas para el modelo de prediccion de fuga (churn).
Todas las variables se calculan exclusivamente a partir de las resenas en la
ventana de observacion o previas, sin leer user_limpio ni utilizar useful.
"""

from datetime import date
import json
from pathlib import Path
import polars as pl

from modelo.config_modelo import CORTE
from modelo.etiquetar import (
    obtener_limites_temporales,
    identificar_usuarios_elegibles,
    calcular_etiqueta_fuga,
    asignar_particion,
)


def calcular_promedios_esperados(
    df_resenas_philly: pl.DataFrame,
    fin_obs: date,
    col_fecha: str = "fecha",
) -> pl.DataFrame:
    """
    Calcula los promedios esperados de sentimiento VADER y BERT por nivel de estrellas,
    utilizando exclusivamente las resenas de Filadelfia anteriores a la fecha de corte.
    """
    pre_corte = df_resenas_philly.filter(
        pl.col(col_fecha).cast(pl.Date) < fin_obs
    )

    esperados = (
        pre_corte.group_by("stars")
        .agg(
            pl.col("puntaje_vader").mean().alias("vader_esperado"),
            pl.col("estrellas_bert").mean().alias("bert_esperado"),
        )
        .sort("stars")
    )
    return esperados


def guardar_promedios_esperados_json(
    df_esperados: pl.DataFrame,
    ruta_salida: Path,
) -> None:
    """Guarda los promedios esperados en un archivo JSON."""
    dict_salida = {
        str(row["stars"]): {
            "vader_esperado": float(row["vader_esperado"]),
            "bert_esperado": float(row["bert_esperado"]),
        }
        for row in df_esperados.iter_rows(named=True)
    }
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta_salida, "w", encoding="utf-8") as f:
        json.dump(dict_salida, f, indent=2, ensure_ascii=False)


def extraer_caracteristicas_observacion(
    df_resenas: pl.DataFrame,
    df_elegibles: pl.DataFrame,
    limites: dict[str, date],
    df_esperados: pl.DataFrame,
    col_fecha: str = "fecha",
) -> pl.DataFrame:
    """
    Calcula caracteristicas de actividad, estrellas, y las 12 metricas simetricas
    para VADER y BERT sobre la ventana de observacion [inicio_obs, fin_obs).
    """
    inicio_obs = limites["inicio_obs"]
    fin_obs = limites["fin_obs"]

    # Filtrar resenas de observacion de los usuarios elegibles
    obs_df = (
        df_resenas.filter(
            (pl.col(col_fecha).cast(pl.Date) >= inicio_obs)
            & (pl.col(col_fecha).cast(pl.Date) < fin_obs)
        )
        .join(df_elegibles.select("user_id"), on="user_id", how="inner")
        .join(df_esperados, on="stars", how="left")
        .sort(["user_id", col_fecha])
    )

    # Calcular variables auxiliares por resena
    obs_df = obs_df.with_columns(
        (pl.col(col_fecha).cast(pl.Date) - inicio_obs).dt.total_days().alias("_dias_obs"),
        (pl.col("puntaje_vader") - pl.col("vader_esperado")).alias("_res_vader"),
        (pl.col("estrellas_bert") - pl.col("bert_esperado")).alias("_res_bert"),
    )

    # Agregaciones por usuario
    feats = (
        obs_df.group_by("user_id")
        .agg(
            # Fechas y lapso temporal
            pl.col(col_fecha).min().alias("_fecha_primera_obs"),
            pl.col(col_fecha).max().alias("_fecha_ultima_obs"),
            pl.col("business_id").n_unique().alias("n_negocios_obs"),

            # Estrellas de calificacion (8)
            pl.col("stars").mean().alias("stars_media_obs"),
            pl.col("stars").std().alias("stars_std_obs"),
            pl.col("stars").min().alias("stars_min_obs"),
            pl.col("stars").max().alias("stars_max_obs"),
            pl.col("stars").first().alias("stars_primera_obs"),
            pl.col("stars").last().alias("stars_ultima_obs"),
            pl.cov("_dias_obs", "stars").alias("_cov_stars"),
            pl.var("_dias_obs").alias("_var_dias"),

            # Familia VADER (12 variables)
            pl.col("puntaje_vader").mean().alias("vader_media_obs"),
            pl.col("puntaje_vader").std().alias("vader_std_obs"),
            pl.col("puntaje_vader").min().alias("vader_min_obs"),
            pl.col("puntaje_vader").max().alias("vader_max_obs"),
            pl.col("puntaje_vader").first().alias("vader_primera_obs"),
            pl.col("puntaje_vader").last().alias("vader_ultima_obs"),
            pl.cov("_dias_obs", "puntaje_vader").alias("_cov_vader"),
            pl.col("_res_vader").mean().alias("vader_residuo_medio_obs"),
            pl.cov("_dias_obs", "_res_vader").alias("_cov_res_vader"),
            pl.col("_res_vader").last().alias("vader_residuo_ultimo_obs"),
            pl.col("_res_vader").abs().mean().alias("vader_residuo_abs_medio_obs"),

            # Familia BERT (12 variables)
            pl.col("estrellas_bert").mean().alias("bert_media_obs"),
            pl.col("estrellas_bert").std().alias("bert_std_obs"),
            pl.col("estrellas_bert").min().alias("bert_min_obs"),
            pl.col("estrellas_bert").max().alias("bert_max_obs"),
            pl.col("estrellas_bert").first().alias("bert_primera_obs"),
            pl.col("estrellas_bert").last().alias("bert_ultima_obs"),
            pl.cov("_dias_obs", "estrellas_bert").alias("_cov_bert"),
            pl.col("_res_bert").mean().alias("bert_residuo_medio_obs"),
            pl.cov("_dias_obs", "_res_bert").alias("_cov_res_bert"),
            pl.col("_res_bert").last().alias("bert_residuo_ultimo_obs"),
            pl.col("_res_bert").abs().mean().alias("bert_residuo_abs_medio_obs"),
        )
        .with_columns(
            # Pendientes temporales
            pl.when(pl.col("_var_dias") > 0)
            .then(pl.col("_cov_stars") / pl.col("_var_dias"))
            .otherwise(0.0)
            .fill_null(0.0)
            .alias("pendiente_stars_obs"),

            pl.when(pl.col("_var_dias") > 0)
            .then(pl.col("_cov_vader") / pl.col("_var_dias"))
            .otherwise(0.0)
            .fill_null(0.0)
            .alias("vader_pendiente_obs"),

            pl.when(pl.col("_var_dias") > 0)
            .then(pl.col("_cov_res_vader") / pl.col("_var_dias"))
            .otherwise(0.0)
            .fill_null(0.0)
            .alias("vader_residuo_pendiente_obs"),

            pl.when(pl.col("_var_dias") > 0)
            .then(pl.col("_cov_bert") / pl.col("_var_dias"))
            .otherwise(0.0)
            .fill_null(0.0)
            .alias("bert_pendiente_obs"),

            pl.when(pl.col("_var_dias") > 0)
            .then(pl.col("_cov_res_bert") / pl.col("_var_dias"))
            .otherwise(0.0)
            .fill_null(0.0)
            .alias("bert_residuo_pendiente_obs"),

            # Deltas (ultima - primera)
            (pl.col("stars_ultima_obs") - pl.col("stars_primera_obs")).alias("stars_delta_obs"),
            (pl.col("vader_ultima_obs") - pl.col("vader_primera_obs")).alias("vader_delta_obs"),
            (pl.col("bert_ultima_obs") - pl.col("bert_primera_obs")).alias("bert_delta_obs"),

            # Lapsos y recencia
            (pl.col("_fecha_ultima_obs").cast(pl.Date) - pl.col("_fecha_primera_obs").cast(pl.Date))
            .dt.total_days()
            .alias("dias_activo_obs"),
            (fin_obs - pl.col("_fecha_ultima_obs").cast(pl.Date))
            .dt.total_days()
            .alias("recencia_dias_obs"),

            # Imputacion de desviaciones nulas
            pl.col("stars_std_obs").fill_null(0.0),
            pl.col("vader_std_obs").fill_null(0.0),
            pl.col("bert_std_obs").fill_null(0.0),
        )
        .drop([
            "_cov_stars", "_cov_vader", "_cov_bert",
            "_cov_res_vader", "_cov_res_bert",
            "_var_dias", "_fecha_primera_obs", "_fecha_ultima_obs"
        ])
    )

    return feats


def extraer_caracteristicas_historial(
    df_resenas: pl.DataFrame,
    df_elegibles: pl.DataFrame,
    limites: dict[str, date],
    col_fecha: str = "fecha",
) -> pl.DataFrame:
    """
    Calcula caracteristicas de historial previo a la observacion (sin usar user_limpio):
    - n_resenas_previas: resenas anteriores a inicio_obs.
    - antiguedad_primera_resena_dias: dias desde la primera resena historica del usuario hasta fin_obs.
    """
    inicio_obs = limites["inicio_obs"]
    fin_obs = limites["fin_obs"]

    # 1. Resenas anteriores a inicio_obs
    previas = (
        df_resenas.filter(pl.col(col_fecha).cast(pl.Date) < inicio_obs)
        .join(df_elegibles.select("user_id"), on="user_id", how="inner")
        .group_by("user_id")
        .agg(pl.len().alias("n_resenas_previas"))
    )

    # 2. Primera resena historica de toda la vida del usuario (hasta fin_obs)
    primera_resena = (
        df_resenas.filter(pl.col(col_fecha).cast(pl.Date) < fin_obs)
        .join(df_elegibles.select("user_id"), on="user_id", how="inner")
        .group_by("user_id")
        .agg(
            (fin_obs - pl.col(col_fecha).cast(pl.Date).min())
            .dt.total_days()
            .alias("antiguedad_primera_resena_dias")
        )
    )

    # Unir ambas metricas historicas
    historial = (
        df_elegibles.select("user_id")
        .join(previas, on="user_id", how="left")
        .join(primera_resena, on="user_id", how="left")
        .with_columns(
            pl.col("n_resenas_previas").fill_null(0),
        )
    )

    return historial


def construir_tabla_modelo(
    df_resenas: pl.DataFrame,
    limites: dict[str, date],
    df_esperados: pl.DataFrame,
    es_entrenamiento: bool = True,
    usuarios_excluidos: set[str] | None = None,
    col_fecha: str = "fecha",
) -> pl.DataFrame:
    """
    Construye la tabla final de modelado conteniendo:
    - user_id, fuga, split, n_resenas_pred
    - 19 variables comunes
    - 12 variables VADER
    - 12 variables BERT
    Total: 43 variables predictoras libres de data leakage y sin useful ni user_limpio.
    """
    # 1. Elegibilidad
    elegibles = identificar_usuarios_elegibles(df_resenas, limites, col_fecha=col_fecha)

    # 2. Exclusiones de solapamiento
    if usuarios_excluidos:
        elegibles = elegibles.filter(~pl.col("user_id").is_in(list(usuarios_excluidos)))

    # 3. Etiqueta de fuga
    etiquetados = calcular_etiqueta_fuga(df_resenas, elegibles, limites, col_fecha=col_fecha)

    # 4. Asignacion de particion
    if es_entrenamiento:
        etiquetados = asignar_particion(etiquetados)
    else:
        etiquetados = etiquetados.with_columns(pl.lit("test").alias("split"))

    # 5. Extraccion de caracteristicas de observacion e historial
    feats_obs = extraer_caracteristicas_observacion(
        df_resenas, elegibles, limites, df_esperados, col_fecha=col_fecha
    )
    feats_hist = extraer_caracteristicas_historial(
        df_resenas, elegibles, limites, col_fecha=col_fecha
    )

    # 6. Ensamble y metricas compuestas
    df_completo = (
        etiquetados
        .join(feats_obs, on="user_id", how="inner")
        .join(feats_hist, on="user_id", how="inner")
        .with_columns(
            # Intervalo medio entre resenas consecutivas en observacion
            pl.when(pl.col("n_resenas_obs") > 1)
            .then(pl.col("dias_activo_obs") / (pl.col("n_resenas_obs") - 1))
            .otherwise(0.0)
            .alias("intervalo_medio_resenas_dias_obs"),

            # Cadencia de resenas por mes activo
            (pl.col("n_resenas_obs") / pl.col("n_meses_obs")).alias("cadencia_mensual_obs"),

            # Diversidad de negocios
            (pl.col("n_negocios_obs") / pl.col("n_resenas_obs")).alias("ratio_negocios_unicos_obs"),

            # Proporcion de la actividad en observacion frente a toda la historia
            (pl.col("n_resenas_obs") / (pl.col("n_resenas_obs") + pl.col("n_resenas_previas"))).alias("ratio_obs_vs_total"),
        )
    )

    return df_completo
