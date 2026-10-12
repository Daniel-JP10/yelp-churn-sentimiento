"""
Ingenieria de caracteristicas para el modelo de prediccion de fuga (churn).
Todas las variables se calculan exclusivamente a partir de informacion previa
o interna a la ventana de observacion para evitar cualquier tipo de data leakage.
"""

from datetime import date
import polars as pl

from modelo.config_modelo import CORTE
from modelo.etiquetar import (
    obtener_limites_temporales,
    identificar_usuarios_elegibles,
    calcular_etiqueta_fuga,
    asignar_particion,
)


def extraer_caracteristicas_observacion(
    df_resenas: pl.DataFrame,
    df_elegibles: pl.DataFrame,
    limites: dict[str, date],
    col_fecha: str = "fecha",
) -> pl.DataFrame:
    """
    Calcula caracteristicas de actividad, calificacion, sentimiento y dinamica temporal
    restringidas estrictamente a la ventana de observacion [inicio_obs, fin_obs).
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
        .sort(["user_id", col_fecha])
    )

    # Variable auxiliar para calcular pendientes temporales
    obs_df = obs_df.with_columns(
        (pl.col(col_fecha).cast(pl.Date) - inicio_obs).dt.total_days().alias("_dias_obs")
    )

    # Agregaciones por usuario
    feats = (
        obs_df.group_by("user_id")
        .agg(
            # Fechas y lapso temporal
            pl.col(col_fecha).min().alias("_fecha_primera_obs"),
            pl.col(col_fecha).max().alias("_fecha_ultima_obs"),
            pl.col("business_id").n_unique().alias("n_negocios_obs"),
            # Votos utiles
            pl.col("useful").sum().alias("useful_total_obs"),
            pl.col("useful").mean().alias("useful_promedio_obs"),
            # Estrellas de calificacion
            pl.col("stars").mean().alias("stars_media_obs"),
            pl.col("stars").std().alias("stars_std_obs"),
            pl.col("stars").min().alias("stars_min_obs"),
            pl.col("stars").max().alias("stars_max_obs"),
            pl.col("stars").first().alias("stars_primera_obs"),
            pl.col("stars").last().alias("stars_ultima_obs"),
            pl.cov("_dias_obs", "stars").alias("_cov_stars"),
            pl.var("_dias_obs").alias("_var_dias"),
            # Sentimiento BERT
            pl.col("estrellas_bert").mean().alias("bert_media_obs"),
            pl.col("estrellas_bert").std().alias("bert_std_obs"),
            pl.col("estrellas_bert").min().alias("bert_min_obs"),
            pl.col("estrellas_bert").max().alias("bert_max_obs"),
            pl.col("estrellas_bert").first().alias("bert_primera_obs"),
            pl.col("estrellas_bert").last().alias("bert_ultima_obs"),
            pl.cov("_dias_obs", "estrellas_bert").alias("_cov_bert"),
            pl.col("confianza_bert").mean().alias("confianza_bert_media_obs"),
            # Sentimiento VADER
            pl.col("puntaje_vader").mean().alias("vader_media_obs"),
            pl.col("puntaje_vader").std().alias("vader_std_obs"),
            pl.col("puntaje_vader").first().alias("vader_primera_obs"),
            pl.col("puntaje_vader").last().alias("vader_ultima_obs"),
            pl.cov("_dias_obs", "puntaje_vader").alias("_cov_vader"),
            # Proporciones y divergencia de sentimiento
            (pl.col("estrellas_bert") <= 2.0).mean().alias("pct_resenas_negativas_obs"),
            (pl.col("estrellas_bert") >= 4.0).mean().alias("pct_resenas_positivas_obs"),
            (pl.col("stars") - pl.col("estrellas_bert")).mean().alias("brecha_sentimiento_media_obs"),
            (pl.col("stars") - pl.col("estrellas_bert")).abs().mean().alias("brecha_sentimiento_abs_media_obs"),
            ((pl.col("stars") - pl.col("estrellas_bert")).abs() >= 2.0).mean().alias("pct_inconsistencia_obs"),
        )
        .with_columns(
            # Pendientes temporales de regresion simple (tasa de cambio en el tiempo)
            pl.when(pl.col("_var_dias") > 0)
            .then(pl.col("_cov_stars") / pl.col("_var_dias"))
            .otherwise(0.0)
            .fill_null(0.0)
            .alias("pendiente_stars_obs"),

            pl.when(pl.col("_var_dias") > 0)
            .then(pl.col("_cov_bert") / pl.col("_var_dias"))
            .otherwise(0.0)
            .fill_null(0.0)
            .alias("pendiente_bert_obs"),

            pl.when(pl.col("_var_dias") > 0)
            .then(pl.col("_cov_vader") / pl.col("_var_dias"))
            .otherwise(0.0)
            .fill_null(0.0)
            .alias("pendiente_vader_obs"),

            # Deltas (ultima - primera)
            (pl.col("stars_ultima_obs") - pl.col("stars_primera_obs")).alias("stars_delta_obs"),
            (pl.col("bert_ultima_obs") - pl.col("bert_primera_obs")).alias("bert_delta_obs"),
            (pl.col("vader_ultima_obs") - pl.col("vader_primera_obs")).alias("vader_delta_obs"),

            # Lapsos y recencia
            (pl.col("_fecha_ultima_obs").cast(pl.Date) - pl.col("_fecha_primera_obs").cast(pl.Date))
            .dt.total_days()
            .alias("dias_activo_obs"),
            (fin_obs - pl.col("_fecha_ultima_obs").cast(pl.Date))
            .dt.total_days()
            .alias("recencia_dias_obs"),

            # Imputacion de desviaciones nulas cuando varianza es 0
            pl.col("stars_std_obs").fill_null(0.0),
            pl.col("bert_std_obs").fill_null(0.0),
            pl.col("vader_std_obs").fill_null(0.0),
        )
        .drop(["_cov_stars", "_cov_bert", "_cov_vader", "_var_dias", "_fecha_primera_obs", "_fecha_ultima_obs"])
    )

    return feats


def extraer_caracteristicas_historial(
    df_resenas: pl.DataFrame,
    df_users: pl.DataFrame,
    df_elegibles: pl.DataFrame,
    limites: dict[str, date],
    col_fecha: str = "fecha",
) -> pl.DataFrame:
    """
    Calcula caracteristicas de historial previo a la ventana de observacion:
    - Resenas previas a inicio_obs (estrictamente fecha < inicio_obs).
    - Antiguedad de cuenta desde fecha_registro de user_limpio.
    """
    inicio_obs = limites["inicio_obs"]
    fin_obs = limites["fin_obs"]

    # 1. Resenas historicas anteriores a inicio_obs
    hist_previo = (
        df_resenas.filter(pl.col(col_fecha).cast(pl.Date) < inicio_obs)
        .join(df_elegibles.select("user_id"), on="user_id", how="inner")
        .group_by("user_id")
        .agg(
            pl.len().alias("n_resenas_previas"),
            pl.col(col_fecha).min().alias("_fecha_primera_resena_hist"),
        )
    )

    # 2. Antiguedad de la cuenta usando fecha_registro (inmutable)
    user_registro = (
        df_users.select(["user_id", "fecha_registro"])
        .join(df_elegibles.select("user_id"), on="user_id", how="inner")
        .with_columns(
            (fin_obs - pl.col("fecha_registro").cast(pl.Date))
            .dt.total_days()
            .alias("antiguedad_cuenta_dias")
        )
        .drop("fecha_registro")
    )

    # 3. Unir ambas fuentes historicas
    historial = (
        df_elegibles.select("user_id")
        .join(user_registro, on="user_id", how="left")
        .join(hist_previo, on="user_id", how="left")
        .with_columns(
            pl.col("n_resenas_previas").fill_null(0),
            pl.when(pl.col("_fecha_primera_resena_hist").is_not_null())
            .then((fin_obs - pl.col("_fecha_primera_resena_hist").cast(pl.Date)).dt.total_days())
            .otherwise(pl.col("antiguedad_cuenta_dias"))
            .alias("antiguedad_primera_resena_dias"),
        )
        .drop("_fecha_primera_resena_hist")
    )

    return historial


def construir_tabla_modelo(
    df_resenas: pl.DataFrame,
    df_users: pl.DataFrame,
    limites: dict[str, date],
    es_entrenamiento: bool = True,
    usuarios_excluidos: set[str] | None = None,
    col_fecha: str = "fecha",
) -> pl.DataFrame:
    """
    Construye el conjunto completo de datos para modelado:
    1. Identifica usuarios elegibles en observacion.
    2. Excluye usuarios vetados (por solapamiento cross-city).
    3. Calcula la etiqueta de fuga.
    4. Asigna split 'train'/'val' (si es_entrenamiento) o 'test' (si es prueba).
    5. Extrae caracteristicas de observacion e historicas libres de leakage.
    6. Ensambla y deriva metricas compuestas finales.
    """
    # 1. Elegibilidad
    elegibles = identificar_usuarios_elegibles(df_resenas, limites, col_fecha=col_fecha)

    # 2. Exclusiones
    if usuarios_excluidos:
        elegibles = elegibles.filter(~pl.col("user_id").is_in(list(usuarios_excluidos)))

    # 3. Etiqueta de fuga
    etiquetados = calcular_etiqueta_fuga(df_resenas, elegibles, limites, col_fecha=col_fecha)

    # 4. Asignacion de particion
    if es_entrenamiento:
        etiquetados = asignar_particion(etiquetados)
    else:
        etiquetados = etiquetados.with_columns(pl.lit("test").alias("split"))

    # 5. Extraccion de caracteristicas
    feats_obs = extraer_caracteristicas_observacion(df_resenas, elegibles, limites, col_fecha=col_fecha)
    feats_hist = extraer_caracteristicas_historial(df_resenas, df_users, elegibles, limites, col_fecha=col_fecha)

    # 6. Ensamble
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

            # Variedad de negocios
            (pl.col("n_negocios_obs") / pl.col("n_resenas_obs")).alias("ratio_negocios_unicos_obs"),

            # Proporcion de la actividad en observacion frente a toda la historia previa
            (pl.col("n_resenas_obs") / (pl.col("n_resenas_obs") + pl.col("n_resenas_previas"))).alias("ratio_obs_vs_total"),
        )
    )

    return df_completo
