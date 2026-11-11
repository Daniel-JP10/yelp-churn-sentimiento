import os
import sys
import json
import datetime
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import xgboost as xgb
import joblib

RAIZ = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
DIR_SCRATCH_OLD = Path("C:/Users/andre/.gemini/antigravity-ide/brain/70d6e713-1abc-4995-be2d-ac4cb32127a0/scratch")
DIR_MODELO = RAIZ / "data/processed/modelo"

def log_print(msg):
    print(msg, flush=True)

def main():
    log_print("=== INICIANDO SCRIPT 29: INVESTIGACIÓN FORENSE SEGUNDA PASADA ===")
    resultados = {}

    # -------------------------------------------------------------------------
    # R2: FECHAS DE CORTE Y PARTICIÓN MULTICORTE
    # -------------------------------------------------------------------------
    log_print("\n--- [R2] Fechas de corte y partición multicorte ---")
    p_train = DIR_MODELO / "dataset_entrenamiento_multicorte_philadelphia.parquet"
    p_comp = DIR_MODELO / "dataset_multicorte_philadelphia_completo.parquet"

    df_train = pl.read_parquet(p_train)
    df_comp = pl.read_parquet(p_comp)

    log_print(f"Train parquet shape: {df_train.shape}, cols: {df_train.columns[:6]}")
    log_print(f"Completo parquet shape: {df_comp.shape}, cols: {df_comp.columns[:6]}")

    corte_col_train = [c for c in df_train.columns if "corte" in c or "fecha" in c]
    corte_col_comp = [c for c in df_comp.columns if "corte" in c or "fecha" in c]
    log_print(f"Columnas temporales en train: {corte_col_train}")
    log_print(f"Columnas temporales en completo: {corte_col_comp}")

    # Conteo por corte en train
    conteo_train = {}
    if "fecha_corte" in df_train.columns:
        conteo_train = df_train.group_by("fecha_corte").len().sort("fecha_corte").to_dicts()
    elif "corte" in df_train.columns:
        conteo_train = df_train.group_by("corte").len().sort("corte").to_dicts()

    # Conteo por corte y split en completo
    conteo_comp = {}
    if "fecha_corte" in df_comp.columns and "split" in df_comp.columns:
        conteo_comp = df_comp.group_by(["fecha_corte", "split"]).len().sort(["fecha_corte", "split"]).to_dicts()
    elif "corte" in df_comp.columns and "split" in df_comp.columns:
        conteo_comp = df_comp.group_by(["corte", "split"]).len().sort(["corte", "split"]).to_dicts()

    usuarios_unicos_train = df_train["user_id"].n_unique()
    usuarios_unicos_comp = df_comp["user_id"].n_unique()
    filas_train = df_train.height
    filas_comp = df_comp.height

    # Como se separaron los 1,170 de validacion
    df_val = df_comp.filter(pl.col("split") == "val") if "split" in df_comp.columns else None
    val_filas = df_val.height if df_val is not None else 0
    val_fugas = df_val.filter(pl.col("fuga") == 1).height if df_val is not None else 0
    val_usuarios = df_val["user_id"].n_unique() if df_val is not None else 0

    log_print(f"Train filas: {filas_train}, usuarios únicos: {usuarios_unicos_train}")
    log_print(f"Completo filas: {filas_comp}, usuarios únicos: {usuarios_unicos_comp}")
    log_print(f"Conteo train por corte: {conteo_train}")
    log_print(f"Conteo completo por corte y split: {conteo_comp}")
    log_print(f"Val filas: {val_filas}, fugas: {val_fugas}, usuarios: {val_usuarios}")

    resultados["R2"] = {
        "train_filas": filas_train,
        "train_usuarios_unicos": usuarios_unicos_train,
        "completo_filas": filas_comp,
        "completo_usuarios_unicos": usuarios_unicos_comp,
        "conteo_train_cortes": conteo_train,
        "conteo_completo_cortes_split": conteo_comp,
        "val_filas": val_filas,
        "val_fugas": val_fugas,
        "val_usuarios": val_usuarios
    }

    # -------------------------------------------------------------------------
    # R7: ELEGIBLES DE TAMPA (3,744 vs 3,734)
    # -------------------------------------------------------------------------
    log_print("\n--- [R7] Elegibles de Tampa: 3,744 vs 3,734 ---")
    p_tampa = DIR_MODELO / "dataset_prueba_tampa.parquet"
    df_tampa = pl.read_parquet(p_tampa)
    users_tampa_parquet = set(df_tampa["user_id"].to_list())
    log_print(f"Usuarios en dataset_prueba_tampa.parquet: {len(users_tampa_parquet)}")

    # Calcular elegibles directamente de review_tampa_limpio.parquet o review_tampa_sentimiento.parquet
    p_rev_tampa = RAIZ / "data/processed/sentimiento/review_tampa_sentimiento.parquet"
    if not p_rev_tampa.exists():
        p_rev_tampa = RAIZ / "data/processed/limpio/review_tampa_limpio.parquet"

    df_rev_t = pl.read_parquet(p_rev_tampa)
    corte_tampa = datetime.date(2019, 1, 1)
    obs_inicio = datetime.date(2018, 1, 1)
    obs_fin = datetime.date(2018, 12, 31)

    df_obs_t = df_rev_t.filter((pl.col("fecha") >= obs_inicio) & (pl.col("fecha") <= obs_fin))
    user_eleg_t = (
        df_obs_t.with_columns(pl.col("fecha").dt.strftime("%Y-%m").alias("mes_cal"))
        .group_by("user_id")
        .agg([
            pl.len().alias("n_resenas"),
            pl.col("mes_cal").n_unique().alias("n_meses")
        ])
        .filter((pl.col("n_resenas") >= 3) & (pl.col("n_meses") >= 2))
    )
    users_eleg_3744 = set(user_eleg_t["user_id"].to_list())
    log_print(f"Usuarios elegibles calculados en observación Tampa: {len(users_eleg_3744)}")

    dif_excluidos = users_eleg_3744 - users_tampa_parquet
    dif_extra = users_tampa_parquet - users_eleg_3744
    log_print(f"Usuarios excluidos ({len(dif_excluidos)}): {dif_excluidos}")
    log_print(f"Usuarios extra en parquet ({len(dif_extra)}): {dif_extra}")

    # Investigar por qué se excluyeron esos usuarios
    detalle_excluidos = []
    for u in dif_excluidos:
        u_revs = df_rev_t.filter(pl.col("user_id") == u)
        u_obs = df_obs_t.filter(pl.col("user_id") == u)
        detalle_excluidos.append({
            "user_id": u,
            "total_resenas": u_revs.height,
            "resenas_obs": u_obs.height,
            "fechas_obs": [str(d) for d in u_obs["fecha"].to_list()],
            "negocios": u_obs["business_id"].to_list() if "business_id" in u_obs.columns else []
        })
    log_print(f"Detalle excluidos: {detalle_excluidos}")

    resultados["R7"] = {
        "n_elegibles_calculados": len(users_eleg_3744),
        "n_parquet": len(users_tampa_parquet),
        "usuarios_excluidos": list(dif_excluidos),
        "detalle_excluidos": detalle_excluidos
    }

    # Guardar resultados preliminares
    out_json = RAIZ / "documentos/auditoria_forense/auditoria_segunda_pasada_parcial.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, default=str)
    log_print(f"Guardado parcial en {out_json}")

if __name__ == "__main__":
    main()
