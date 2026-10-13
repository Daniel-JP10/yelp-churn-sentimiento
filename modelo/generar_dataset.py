"""
Pipeline para generar los conjuntos de datos definitivos de modelado:
1. Filadelfia (entrenamiento y validacion): data/processed/modelo/dataset_entrenamiento_philadelphia.parquet
2. Tampa (prueba externa de generalizacion): data/processed/modelo/dataset_prueba_tampa.parquet
3. Promedios esperados de sentimiento: data/processed/modelo/promedios_esperados_sentimiento.json
4. Metadatos de caracteristicas: data/processed/modelo/metadata_features.json
"""

import json
import logging
from pathlib import Path
import polars as pl

from modelo.config_modelo import (
    DIR_RESENAS,
    DIR_SALIDA,
    CIUDAD_ENTRENAMIENTO,
    CIUDAD_PRUEBA,
    EXCLUIR_SOLAPADOS_TEST,
    CORTE,
    MESES_OBSERVACION,
    MESES_PREDICCION,
)
from modelo.etiquetar import obtener_limites_temporales, identificar_usuarios_elegibles
from modelo.caracteristicas import (
    calcular_promedios_esperados,
    guardar_promedios_esperados_json,
    construir_tabla_modelo,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("generar_dataset")


DICCIONARIO_METADATOS = {
    # Metadatos y objetivo
    "user_id": {"rol": "identificador", "tipo": "String", "descripcion": "Identificador unico de usuario en Yelp."},
    "fuga": {"rol": "objetivo", "tipo": "Int8", "descripcion": "Etiqueta binaria de abandono: 1 si no escribio resenas en prediccion, 0 si escribio al menos una."},
    "split": {"rol": "particion", "tipo": "String", "descripcion": "Particion del dato: train (80% Filadelfia), val (20% Filadelfia), o test (Tampa)."},
    "n_resenas_pred": {"rol": "auditoria", "tipo": "UInt32", "descripcion": "Cantidad de resenas en la ventana de prediccion."},

    # 19 Características comunes (M1, M2, M3)
    "n_resenas_obs": {"rol": "comun", "tipo": "UInt32", "descripcion": "Total de resenas en observacion."},
    "n_meses_obs": {"rol": "comun", "tipo": "UInt32", "descripcion": "Meses calendario distintos con actividad en observacion."},
    "dias_activo_obs": {"rol": "comun", "tipo": "Int64", "descripcion": "Dias entre la primera y ultima resena en observacion."},
    "recencia_dias_obs": {"rol": "comun", "tipo": "Int64", "descripcion": "Dias desde la ultima resena en observacion hasta el corte."},
    "intervalo_medio_resenas_dias_obs": {"rol": "comun", "tipo": "Float64", "descripcion": "Dias promedio entre resenas sucesivas en observacion."},
    "cadencia_mensual_obs": {"rol": "comun", "tipo": "Float64", "descripcion": "Resenas por mes activo en observacion."},
    "n_negocios_obs": {"rol": "comun", "tipo": "UInt32", "descripcion": "Cantidad de negocios unicos evaluados en observacion."},
    "ratio_negocios_unicos_obs": {"rol": "comun", "tipo": "Float64", "descripcion": "Proporcion de negocios unicos sobre resenas en observacion."},
    "n_resenas_previas": {"rol": "comun", "tipo": "UInt32", "descripcion": "Resenas escritas antes del inicio de observacion."},
    "antiguedad_primera_resena_dias": {"rol": "comun", "tipo": "Int64", "descripcion": "Dias desde la primera resena historica hasta el corte."},
    "ratio_obs_vs_total": {"rol": "comun", "tipo": "Float64", "descripcion": "Proporcion de resenas en observacion respecto al total historico."},
    "stars_media_obs": {"rol": "comun", "tipo": "Float64", "descripcion": "Promedio de estrellas en observacion."},
    "stars_std_obs": {"rol": "comun", "tipo": "Float64", "descripcion": "Desviacion estandar de estrellas en observacion."},
    "stars_min_obs": {"rol": "comun", "tipo": "Float64", "descripcion": "Minimo de estrellas en observacion."},
    "stars_max_obs": {"rol": "comun", "tipo": "Float64", "descripcion": "Maximo de estrellas en observacion."},
    "stars_primera_obs": {"rol": "comun", "tipo": "Float64", "descripcion": "Estrellas en la primera resena de observacion."},
    "stars_ultima_obs": {"rol": "comun", "tipo": "Float64", "descripcion": "Estrellas en la ultima resena de observacion."},
    "stars_delta_obs": {"rol": "comun", "tipo": "Float64", "descripcion": "Diferencia de estrellas: ultima - primera en observacion."},
    "pendiente_stars_obs": {"rol": "comun", "tipo": "Float64", "descripcion": "Pendiente lineal de estrellas vs tiempo en observacion."},

    # 12 Características simétricas VADER
    "vader_media_obs": {"rol": "vader", "tipo": "Float32", "descripcion": "Promedio de score VADER en observacion."},
    "vader_std_obs": {"rol": "vader", "tipo": "Float32", "descripcion": "Desviacion estandar de score VADER en observacion."},
    "vader_min_obs": {"rol": "vader", "tipo": "Float32", "descripcion": "Minimo de score VADER en observacion."},
    "vader_max_obs": {"rol": "vader", "tipo": "Float32", "descripcion": "Maximo de score VADER en observacion."},
    "vader_primera_obs": {"rol": "vader", "tipo": "Float32", "descripcion": "Score VADER en la primera resena de observacion."},
    "vader_ultima_obs": {"rol": "vader", "tipo": "Float32", "descripcion": "Score VADER en la ultima resena de observacion."},
    "vader_delta_obs": {"rol": "vader", "tipo": "Float32", "descripcion": "Diferencia VADER: ultimo - primero en observacion."},
    "vader_pendiente_obs": {"rol": "vader", "tipo": "Float64", "descripcion": "Pendiente lineal de VADER vs tiempo en observacion."},
    "vader_residuo_medio_obs": {"rol": "vader", "tipo": "Float32", "descripcion": "Promedio de residuo VADER respecto al esperado por estrellas."},
    "vader_residuo_pendiente_obs": {"rol": "vader", "tipo": "Float64", "descripcion": "Pendiente lineal del residuo VADER vs tiempo en observacion."},
    "vader_residuo_ultimo_obs": {"rol": "vader", "tipo": "Float32", "descripcion": "Residuo VADER de la ultima resena de observacion."},
    "vader_residuo_abs_medio_obs": {"rol": "vader", "tipo": "Float32", "descripcion": "Promedio del residuo absoluto de VADER en observacion."},

    # 12 Características simétricas BERT
    "bert_media_obs": {"rol": "bert", "tipo": "Float32", "descripcion": "Promedio de estrellas BERT en observacion."},
    "bert_std_obs": {"rol": "bert", "tipo": "Float32", "descripcion": "Desviacion estandar de estrellas BERT en observacion."},
    "bert_min_obs": {"rol": "bert", "tipo": "Float32", "descripcion": "Minimo de estrellas BERT en observacion."},
    "bert_max_obs": {"rol": "bert", "tipo": "Float32", "descripcion": "Maximo de estrellas BERT en observacion."},
    "bert_primera_obs": {"rol": "bert", "tipo": "Float32", "descripcion": "Estrellas BERT en la primera resena de observacion."},
    "bert_ultima_obs": {"rol": "bert", "tipo": "Float32", "descripcion": "Estrellas BERT en la ultima resena de observacion."},
    "bert_delta_obs": {"rol": "bert", "tipo": "Float32", "descripcion": "Diferencia BERT: ultimo - primero en observacion."},
    "bert_pendiente_obs": {"rol": "bert", "tipo": "Float64", "descripcion": "Pendiente lineal de BERT vs tiempo en observacion."},
    "bert_residuo_medio_obs": {"rol": "bert", "tipo": "Float32", "descripcion": "Promedio de residuo BERT respecto al esperado por estrellas."},
    "bert_residuo_pendiente_obs": {"rol": "bert", "tipo": "Float64", "descripcion": "Pendiente lineal del residuo BERT vs tiempo en observacion."},
    "bert_residuo_ultimo_obs": {"rol": "bert", "tipo": "Float32", "descripcion": "Residuo BERT de la ultima resena de observacion."},
    "bert_residuo_abs_medio_obs": {"rol": "bert", "tipo": "Float32", "descripcion": "Promedio del residuo absoluto de BERT en observacion."},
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

    # 1. Cargar archivos de entrada de resenas (sin leer user_limpio)
    path_philly_rev = DIR_RESENAS / f"review_{CIUDAD_ENTRENAMIENTO}_sentimiento.parquet"
    path_tampa_rev = DIR_RESENAS / f"review_{CIUDAD_PRUEBA}_sentimiento.parquet"

    logger.info("Cargando resenas de Filadelfia...")
    df_philly_rev = pl.read_parquet(path_philly_rev)

    logger.info("Cargando resenas de Tampa...")
    df_tampa_rev = pl.read_parquet(path_tampa_rev)

    # 2. Calcular y guardar promedios esperados de sentimiento (solo Filadelfia pre-corte)
    logger.info("Calculando promedios esperados de sentimiento en Filadelfia antes del corte...")
    df_esperados = calcular_promedios_esperados(df_philly_rev, limites["fin_obs"])
    ruta_esperados = DIR_SALIDA / "promedios_esperados_sentimiento.json"
    guardar_promedios_esperados_json(df_esperados, ruta_esperados)
    logger.info("Promedios esperados guardados en %s", ruta_esperados)

    # 3. Identificar solapamiento entre ciudades para exclusion en test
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

    # 4. Generar conjunto de datos de Filadelfia (Train / Val)
    logger.info("Generando dataset de modelado para Filadelfia (43 caracteristicas predictoras)...")
    df_modelo_philly = construir_tabla_modelo(
        df_philly_rev,
        limites,
        df_esperados,
        es_entrenamiento=True,
    )
    validar_integridad_dataset(df_modelo_philly, "Filadelfia")

    # 5. Generar conjunto de datos de Tampa (Test externo)
    logger.info("Generando dataset de modelado para Tampa (43 caracteristicas predictoras)...")
    df_modelo_tampa = construir_tabla_modelo(
        df_tampa_rev,
        limites,
        df_esperados,
        es_entrenamiento=False,
        usuarios_excluidos=usuarios_excluidos,
    )
    validar_integridad_dataset(df_modelo_tampa, "Tampa")

    # 6. Guardar archivos parquet
    out_philly = DIR_SALIDA / f"dataset_entrenamiento_{CIUDAD_ENTRENAMIENTO}.parquet"
    out_tampa = DIR_SALIDA / f"dataset_prueba_{CIUDAD_PRUEBA}.parquet"
    out_metadata = DIR_SALIDA / "metadata_features.json"

    logger.info("Guardando %s...", out_philly)
    df_modelo_philly.write_parquet(out_philly)

    logger.info("Guardando %s...", out_tampa)
    df_modelo_tampa.write_parquet(out_tampa)

    # 7. Guardar metadatos JSON
    logger.info("Guardando metadatos en %s...", out_metadata)
    with open(out_metadata, "w", encoding="utf-8") as f:
        json.dump(
            {
                "corte": str(CORTE),
                "meses_observacion": MESES_OBSERVACION,
                "meses_prediccion": MESES_PREDICCION,
                "total_columnas": len(DICCIONARIO_METADATOS),
                "caracteristicas_comunes": [k for k, v in DICCIONARIO_METADATOS.items() if v["rol"] == "comun"],
                "caracteristicas_vader": [k for k, v in DICCIONARIO_METADATOS.items() if v["rol"] == "vader"],
                "caracteristicas_bert": [k for k, v in DICCIONARIO_METADATOS.items() if v["rol"] == "bert"],
                "columnas": DICCIONARIO_METADATOS,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # 8. Resumen estadistico
    logger.info("=== RESUMEN FINAL ===")
    logger.info(
        "Filadelfia: %d usuarios | Fuga: %d (%.2f%%) | Columnas: %d",
        len(df_modelo_philly),
        df_modelo_philly["fuga"].sum(),
        df_modelo_philly["fuga"].sum() / len(df_modelo_philly) * 100,
        len(df_modelo_philly.columns),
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
        "Tampa: %d usuarios | Fuga: %d (%.2f%%) | Columnas: %d",
        len(df_modelo_tampa),
        df_modelo_tampa["fuga"].sum(),
        df_modelo_tampa["fuga"].sum() / len(df_modelo_tampa) * 100,
        len(df_modelo_tampa.columns),
    )
    logger.info("Generacion completada con exito.")


if __name__ == "__main__":
    main()
