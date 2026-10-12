"""
Pipeline para generar los conjuntos de datos definitivos de modelado:
1. Filadelfia (entrenamiento y validacion): data/processed/modelo/dataset_entrenamiento_philadelphia.parquet
2. Tampa (prueba externa de generalizacion): data/processed/modelo/dataset_prueba_tampa.parquet
3. Metadatos de caracteristicas: data/processed/modelo/metadata_features.json
"""

import json
import logging
from pathlib import Path
import polars as pl

from modelo.config_modelo import (
    DIR_RESENAS,
    DIR_USUARIOS,
    DIR_SALIDA,
    CIUDAD_ENTRENAMIENTO,
    CIUDAD_PRUEBA,
    EXCLUIR_SOLAPADOS_TEST,
    CORTE,
    MESES_OBSERVACION,
    MESES_PREDICCION,
)
from modelo.etiquetar import obtener_limites_temporales, identificar_usuarios_elegibles
from modelo.caracteristicas import construir_tabla_modelo

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("generar_dataset")


DICCIONARIO_METADATOS = {
    # Identificadores y objetivos
    "user_id": {
        "rol": "identificador",
        "tipo": "String",
        "descripcion": "Identificador unico de usuario en Yelp.",
    },
    "fuga": {
        "rol": "objetivo",
        "tipo": "Int8",
        "descripcion": "Etiqueta binaria de abandono: 1 si el usuario no escribio ninguna resena en la ventana de prediccion, 0 si escribio al menos una.",
    },
    "split": {
        "rol": "particion",
        "tipo": "String",
        "descripcion": "Segmento al que pertenece el registro: 'train' (80% Filadelfia), 'val' (20% Filadelfia), o 'test' (100% Tampa).",
    },
    "n_resenas_obs": {
        "rol": "caracteristica",
        "tipo": "UInt32",
        "descripcion": "Cantidad total de resenas generadas por el usuario durante la ventana de observacion.",
    },
    "n_meses_obs": {
        "rol": "caracteristica",
        "tipo": "UInt32",
        "descripcion": "Numero de meses calendario distintos en los que el usuario estuvo activo durante la observacion.",
    },
    "n_resenas_pred": {
        "rol": "auditoria",
        "tipo": "UInt32",
        "descripcion": "Cantidad de resenas en la ventana de prediccion (utilizada exclusivamente para definir la etiqueta, no como feature).",
    },
    # Actividad y frecuencia
    "n_negocios_obs": {
        "rol": "caracteristica",
        "tipo": "UInt32",
        "descripcion": "Cantidad de negocios unicos evaluados por el usuario durante la ventana de observacion.",
    },
    "ratio_negocios_unicos_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Proporcion de negocios unicos respecto al total de resenas en observacion (n_negocios_obs / n_resenas_obs).",
    },
    "dias_activo_obs": {
        "rol": "caracteristica",
        "tipo": "Int64",
        "descripcion": "Dias transcurridos entre la primera y la ultima resena del usuario dentro de la ventana de observacion.",
    },
    "recencia_dias_obs": {
        "rol": "caracteristica",
        "tipo": "Int64",
        "descripcion": "Dias transcurridos entre la ultima resena en observacion y la fecha de corte.",
    },
    "intervalo_medio_resenas_dias_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Tiempo promedio en dias entre resenas sucesivas dentro de la ventana de observacion.",
    },
    "cadencia_mensual_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Promedio de resenas por mes activo (n_resenas_obs / n_meses_obs).",
    },
    # Feedback de la comunidad
    "useful_total_obs": {
        "rol": "caracteristica",
        "tipo": "Int64",
        "descripcion": "Total de votos 'util' (useful) recibidos en las resenas de la ventana de observacion.",
    },
    "useful_promedio_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Promedio de votos utiles por resena en la ventana de observacion.",
    },
    # Calificaciones numericas (estrellas)
    "stars_media_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Promedio de estrellas otorgadas en la ventana de observacion.",
    },
    "stars_std_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Desviacion estandar de estrellas otorgadas en la ventana de observacion.",
    },
    "stars_min_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Calificacion minima otorgada en observacion.",
    },
    "stars_max_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Calificacion maxima otorgada en observacion.",
    },
    "stars_primera_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Estrellas otorgadas en la primera resena cronologica de la ventana de observacion.",
    },
    "stars_ultima_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Estrellas otorgadas en la ultima resena cronologica de la ventana de observacion.",
    },
    "stars_delta_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Variacion de estrellas entre la ultima y la primera resena en observacion (stars_ultima - stars_primera).",
    },
    "pendiente_stars_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Pendiente de regresion lineal de estrellas en el tiempo durante observacion (mide evolucion de la satisfaccion).",
    },
    # Sentimiento BERT
    "bert_media_obs": {
        "rol": "caracteristica",
        "tipo": "Float32",
        "descripcion": "Promedio de estrellas estimadas por BERT (1 a 5) en observacion.",
    },
    "bert_std_obs": {
        "rol": "caracteristica",
        "tipo": "Float32",
        "descripcion": "Desviacion estandar del sentimiento estimado por BERT en observacion.",
    },
    "bert_min_obs": {
        "rol": "caracteristica",
        "tipo": "Float32",
        "descripcion": "Puntaje minimo de BERT en observacion.",
    },
    "bert_max_obs": {
        "rol": "caracteristica",
        "tipo": "Float32",
        "descripcion": "Puntaje maximo de BERT en observacion.",
    },
    "bert_primera_obs": {
        "rol": "caracteristica",
        "tipo": "Float32",
        "descripcion": "Puntaje de BERT de la primera resena cronologica en observacion.",
    },
    "bert_ultima_obs": {
        "rol": "caracteristica",
        "tipo": "Float32",
        "descripcion": "Puntaje de BERT de la ultima resena cronologica en observacion.",
    },
    "bert_delta_obs": {
        "rol": "caracteristica",
        "tipo": "Float32",
        "descripcion": "Variacion del sentimiento BERT entre la ultima y la primera resena en observacion.",
    },
    "pendiente_bert_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Pendiente de regresion lineal del sentimiento BERT en el tiempo durante observacion.",
    },
    "confianza_bert_media_obs": {
        "rol": "caracteristica",
        "tipo": "Float32",
        "descripcion": "Confianza promedio del modelo BERT en sus predicciones textuales.",
    },
    # Sentimiento VADER
    "vader_media_obs": {
        "rol": "caracteristica",
        "tipo": "Float32",
        "descripcion": "Promedio del score compuesto de VADER (-1 a +1) en observacion.",
    },
    "vader_std_obs": {
        "rol": "caracteristica",
        "tipo": "Float32",
        "descripcion": "Desviacion estandar del score de VADER en observacion.",
    },
    "vader_primera_obs": {
        "rol": "caracteristica",
        "tipo": "Float32",
        "descripcion": "Score de VADER de la primera resena en observacion.",
    },
    "vader_ultima_obs": {
        "rol": "caracteristica",
        "tipo": "Float32",
        "descripcion": "Score de VADER de la ultima resena en observacion.",
    },
    "vader_delta_obs": {
        "rol": "caracteristica",
        "tipo": "Float32",
        "descripcion": "Variacion del puntaje VADER entre la ultima y la primera resena en observacion.",
    },
    "pendiente_vader_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Pendiente de regresion lineal del puntaje VADER en el tiempo durante observacion.",
    },
    # Calibracion y discrepancia (estrellas vs texto)
    "pct_resenas_negativas_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Proporcion de resenas con sentimiento BERT fuertemente negativo (<= 2 estrellas).",
    },
    "pct_resenas_positivas_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Proporcion de resenas con sentimiento BERT fuertemente positivo (>= 4 estrellas).",
    },
    "brecha_sentimiento_media_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Promedio de la discrepancia directa (stars - estrellas_bert).",
    },
    "brecha_sentimiento_abs_media_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Promedio de la discrepancia absoluta |stars - estrellas_bert|.",
    },
    "pct_inconsistencia_obs": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Proporcion de resenas donde la calificacion discrepa severamente del texto (|stars - bert| >= 2).",
    },
    # Historial pre-observacion (sin data leakage)
    "antiguedad_cuenta_dias": {
        "rol": "caracteristica",
        "tipo": "Int64",
        "descripcion": "Dias de antiguedad de la cuenta en Yelp al momento del corte, basado en fecha_registro inmutable.",
    },
    "n_resenas_previas": {
        "rol": "caracteristica",
        "tipo": "UInt32",
        "descripcion": "Numero de resenas escritas por el usuario antes del inicio de la ventana de observacion.",
    },
    "antiguedad_primera_resena_dias": {
        "rol": "caracteristica",
        "tipo": "Int64",
        "descripcion": "Dias transcurridos desde la primera resena historica de toda la vida del usuario hasta el corte.",
    },
    "ratio_obs_vs_total": {
        "rol": "caracteristica",
        "tipo": "Float64",
        "descripcion": "Proporcion de la vida de actividad del usuario concentrada en la ventana de observacion.",
    },
}


def validar_integridad_dataset(df: pl.DataFrame, nombre: str):
    """Verifica que el dataset cumpla estrictamente los estandares de calidad."""
    nulos = df.null_count().to_dicts()[0]
    columnas_con_nulos = {k: v for k, v in nulos.items() if v > 0}
    if columnas_con_nulos:
        raise ValueError(f"Falla de integridad en {nombre}: columnas con nulos {columnas_con_nulos}")

    if df["user_id"].n_unique() != len(df):
        raise ValueError(f"Falla de integridad en {nombre}: user_id no es unico.")

    logger.info("Integridad validada para %s: %d filas, 0 nulos, claves unicas.", nombre, len(df))


def main():
    DIR_SALIDA.mkdir(parents=True, exist_ok=True)
    limites = obtener_limites_temporales(corte=CORTE, meses_obs=MESES_OBSERVACION, meses_pred=MESES_PREDICCION)
    logger.info("Limites temporales: %s", limites)

    # 1. Cargar archivos de entrada
    path_philly_rev = DIR_RESENAS / f"review_{CIUDAD_ENTRENAMIENTO}_sentimiento.parquet"
    path_philly_usr = DIR_USUARIOS / f"user_{CIUDAD_ENTRENAMIENTO}_limpio.parquet"
    path_tampa_rev = DIR_RESENAS / f"review_{CIUDAD_PRUEBA}_sentimiento.parquet"
    path_tampa_usr = DIR_USUARIOS / f"user_{CIUDAD_PRUEBA}_limpio.parquet"

    logger.info("Cargando Filadelfia...")
    df_philly_rev = pl.read_parquet(path_philly_rev)
    df_philly_usr = pl.read_parquet(path_philly_usr)

    logger.info("Cargando Tampa...")
    df_tampa_rev = pl.read_parquet(path_tampa_rev)
    df_tampa_usr = pl.read_parquet(path_tampa_usr)

    # 2. Identificar solapamiento entre ciudades para exclusion en test
    usuarios_excluidos = set()
    if EXCLUIR_SOLAPADOS_TEST:
        eleg_philly = identificar_usuarios_elegibles(df_philly_rev, limites)
        eleg_tampa = identificar_usuarios_elegibles(df_tampa_rev, limites)
        usuarios_excluidos = set(eleg_philly["user_id"].to_list()).intersection(
            set(eleg_tampa["user_id"].to_list())
        )
        logger.info(
            "Detectados %d usuarios presentes como elegibles en ambas ciudades. Seran excluidos del test de Tampa.",
            len(usuarios_excluidos),
        )

    # 3. Generar conjunto de datos de Filadelfia (Train / Val)
    logger.info("Generando dataset de modelado para Filadelfia...")
    df_modelo_philly = construir_tabla_modelo(
        df_philly_rev,
        df_philly_usr,
        limites,
        es_entrenamiento=True,
    )
    validar_integridad_dataset(df_modelo_philly, "Filadelfia")

    # 4. Generar conjunto de datos de Tampa (Test externo)
    logger.info("Generando dataset de modelado para Tampa...")
    df_modelo_tampa = construir_tabla_modelo(
        df_tampa_rev,
        df_tampa_usr,
        limites,
        es_entrenamiento=False,
        usuarios_excluidos=usuarios_excluidos,
    )
    validar_integridad_dataset(df_modelo_tampa, "Tampa")

    # 5. Guardar archivos parquet
    out_philly = DIR_SALIDA / f"dataset_entrenamiento_{CIUDAD_ENTRENAMIENTO}.parquet"
    out_tampa = DIR_SALIDA / f"dataset_prueba_{CIUDAD_PRUEBA}.parquet"
    out_metadata = DIR_SALIDA / "metadata_features.json"

    logger.info("Guardando %s...", out_philly)
    df_modelo_philly.write_parquet(out_philly)

    logger.info("Guardando %s...", out_tampa)
    df_modelo_tampa.write_parquet(out_tampa)

    # 6. Guardar metadatos JSON
    logger.info("Guardando metadatos en %s...", out_metadata)
    with open(out_metadata, "w", encoding="utf-8") as f:
        json.dump(
            {
                "corte": str(CORTE),
                "meses_observacion": MESES_OBSERVACION,
                "meses_prediccion": MESES_PREDICCION,
                "columnas": DICCIONARIO_METADATOS,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # 7. Resumen estadistico
    logger.info("=== RESUMEN FINAL ===")
    logger.info(
        "Filadelfia: %d usuarios | Fuga: %d (%.2f%%)",
        len(df_modelo_philly),
        df_modelo_philly["fuga"].sum(),
        df_modelo_philly["fuga"].sum() / len(df_modelo_philly) * 100,
    )
    for row in (
        df_modelo_philly.group_by("split")
        .agg(pl.len(), pl.col("fuga").mean() * 100)
        .iter_rows(named=True)
    ):
        logger.info(
            "  Split %s: %d usuarios, tasa fuga %.2f%%",
            row["split"],
            row["len"],
            row["fuga"],
        )

    logger.info(
        "Tampa: %d usuarios | Fuga: %d (%.2f%%)",
        len(df_modelo_tampa),
        df_modelo_tampa["fuga"].sum(),
        df_modelo_tampa["fuga"].sum() / len(df_modelo_tampa) * 100,
    )
    logger.info("Generacion completada con exito.")


if __name__ == "__main__":
    main()
