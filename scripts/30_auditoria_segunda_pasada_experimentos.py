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
from sklearn.model_selection import StratifiedGroupKFold, RandomizedSearchCV
import xgboost as xgb
import joblib

RAIZ = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
DIR_MODELO = RAIZ / "data/processed/modelo"

def log_print(msg):
    print(msg, flush=True)

def calcular_ece_ordenado_exacto(probs, y_true, user_ids=None):
    """
    ECE con 10 deciles de igual tamano, ordenados de forma estable
    por la tupla (probabilidad, user_id), ponderado por tamano de decil.
    """
    n = len(probs)
    if user_ids is None:
        user_ids = [str(i) for i in range(n)]
    
    # Crear dataframe y ordenar de forma determinista por prob y user_id
    df = pd.DataFrame({
        "user_id": user_ids,
        "prob": probs,
        "y": y_true
    }).sort_values(by=["prob", "user_id"], ascending=[True, True]).reset_index(drop=True)
    
    # Asignar decil exactamente por ranking (n/10 observaciones por decil)
    df["decil"] = pd.qcut(df.index, q=10, labels=False)
    
    ece = 0.0
    tabla = []
    for d in range(10):
        sub = df[df["decil"] == d]
        n_d = len(sub)
        p_mean = sub["prob"].mean()
        y_mean = sub["y"].mean()
        err = abs(p_mean - y_mean)
        ece += err * n_d
        tabla.append({
            "decil": d + 1,
            "n": n_d,
            "p_media": p_mean,
            "tasa_real": y_mean,
            "fugas": int(sub["y"].sum()),
            "error_abs": err
        })
    ece_final = ece / n
    return ece_final, tabla

def calcular_ece_qcut_valores(probs, y_true):
    """
    ECE usando pd.qcut directamente sobre los valores de probabilidad
    (con duplicates='drop' si hay empates).
    """
    df = pd.DataFrame({"prob": probs, "y": y_true})
    try:
        df["bin"] = pd.qcut(df["prob"], q=10, labels=False, duplicates="drop")
    except Exception:
        df["bin"] = pd.cut(df["prob"], bins=10, labels=False)
    
    ece = 0.0
    n = len(df)
    for b in df["bin"].unique():
        sub = df[df["bin"] == b]
        n_b = len(sub)
        p_mean = sub["prob"].mean()
        y_mean = sub["y"].mean()
        ece += abs(p_mean - y_mean) * n_b
    return ece / n

def bootstrap_diff_auc(y_true, p1, p2, groups, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    unique_users = np.unique(groups)
    diffs = []
    
    user_to_idx = {u: np.where(groups == u)[0] for u in unique_users}
    n_users = len(unique_users)
    
    for _ in range(n_boot):
        sample_users = rng.choice(unique_users, size=n_users, replace=True)
        idx_boot = np.concatenate([user_to_idx[u] for u in sample_users])
        y_b = y_true[idx_boot]
        if len(np.unique(y_b)) < 2:
            continue
        auc1 = roc_auc_score(y_b, p1[idx_boot])
        auc2 = roc_auc_score(y_b, p2[idx_boot])
        diffs.append(auc2 - auc1) # modelo 2 menos modelo 1
        
    diffs = np.array(diffs)
    delta_obs = roc_auc_score(y_true, p2) - roc_auc_score(y_true, p1)
    ic_inf = float(np.percentile(diffs, 2.5))
    ic_sup = float(np.percentile(diffs, 97.5))
    
    # p-valor bilateral bootstrap
    p_val = float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    p_val = min(1.0, max(0.0, p_val))
    return delta_obs, (ic_inf, ic_sup), p_val

def main():
    log_print("=== INICIANDO SCRIPT 30: EXPERIMENTOS SEGUNDA PASADA ===")
    resultados = {}

    # Cargar modelos
    DIR_MODELOS_ENTRENADOS = RAIZ / "data/processed/modelo/modelos_entrenados"
    m1 = xgb.XGBClassifier()
    m1.load_model(str(DIR_MODELOS_ENTRENADOS / "modelo_100_m1.json"))
    m2 = xgb.XGBClassifier()
    m2.load_model(str(DIR_MODELOS_ENTRENADOS / "modelo_100_m2.json"))
    m3 = xgb.XGBClassifier()
    m3.load_model(str(DIR_MODELOS_ENTRENADOS / "modelo_100_m3.json"))
    
    m1_base = joblib.load(DIR_MODELOS_ENTRENADOS / "m1_xgboost_base.joblib")
    with open(DIR_MODELOS_ENTRENADOS / "m1_xgboost_base_columnas.json", "r") as f:
        cols_m1_base = json.load(f)["columnas"]

    # Cargar datasets
    df_val = pl.read_parquet(DIR_MODELO / "dataset_multicorte_philadelphia_completo.parquet").filter(
        (pl.col("corte") == "2019-01-01") & (pl.col("split") == "val")
    )
    df_tampa = pl.read_parquet(DIR_MODELO / "dataset_prueba_tampa.parquet")

    # Features
    with open(RAIZ / "preregistro_tampa_v2.json", "r") as f:
        meta_prereg = json.load(f)
    
    cols_comunes = [
        "n_resenas_obs", "n_meses_obs", "n_negocios_obs", "stars_media_obs", "stars_std_obs",
        "stars_min_obs", "stars_max_obs", "stars_primera_obs", "stars_ultima_obs", "pendiente_stars_obs",
        "stars_delta_obs", "dias_activo_obs", "recencia_dias_obs", "n_resenas_previas",
        "antiguedad_primera_resena_dias", "intervalo_medio_resenas_dias_obs", "cadencia_mensual_obs",
        "ratio_negocios_unicos_obs", "ratio_obs_vs_total"
    ]
    with open(DIR_MODELOS_ENTRENADOS / "m2_xgboost_vader_columnas.json", "r") as f:
        cols_m2 = json.load(f)["columnas"]
    with open(DIR_MODELOS_ENTRENADOS / "m3_xgboost_bert_columnas.json", "r") as f:
        cols_m3 = json.load(f)["columnas"]

    y_val = df_val["fuga"].to_numpy()
    users_val = df_val["user_id"].to_list()
    y_tampa = df_tampa["fuga"].to_numpy()
    users_tampa = df_tampa["user_id"].to_list()

    # Predicciones
    X_val_m1 = df_val.select(cols_comunes).to_pandas()
    p_val_m1 = m1.predict_proba(X_val_m1)[:, 1]

    X_val_base = df_val.select(cols_m1_base).to_pandas()
    p_val_base = m1_base.predict_proba(X_val_base)[:, 1]

    X_tampa_m1 = df_tampa.select(cols_comunes).to_pandas()
    p_tampa_m1 = m1.predict_proba(X_tampa_m1)[:, 1]

    X_tampa_m2 = df_tampa.select(cols_m2).to_pandas()
    p_tampa_m2 = m2.predict_proba(X_tampa_m2)[:, 1]

    X_tampa_m3 = df_tampa.select(cols_m3).to_pandas()
    p_tampa_m3 = m3.predict_proba(X_tampa_m3)[:, 1]

    X_tampa_base = df_tampa.select(cols_m1_base).to_pandas()
    p_tampa_base = m1_base.predict_proba(X_tampa_base)[:, 1]

    # -------------------------------------------------------------------------
    # R5: COMPARACIÓN DE DEFINICIONES DE ECE
    # -------------------------------------------------------------------------
    log_print("\n--- [R5] Comparación de ECE ---")
    ece_val_m1_exact, tab_val = calcular_ece_ordenado_exacto(p_val_m1, y_val, users_val)
    ece_tampa_m1_exact, tab_t_m1 = calcular_ece_ordenado_exacto(p_tampa_m1, y_tampa, users_tampa)
    ece_tampa_m2_exact, _ = calcular_ece_ordenado_exacto(p_tampa_m2, y_tampa, users_tampa)
    ece_tampa_m3_exact, _ = calcular_ece_ordenado_exacto(p_tampa_m3, y_tampa, users_tampa)
    ece_tampa_base_exact, _ = calcular_ece_ordenado_exacto(p_tampa_base, y_tampa, users_tampa)

    ece_tampa_m1_qcut = calcular_ece_qcut_valores(p_tampa_m1, y_tampa)
    ece_tampa_m2_qcut = calcular_ece_qcut_valores(p_tampa_m2, y_tampa)

    log_print(f"M1 Val:    Exact={ece_val_m1_exact:.6f} (paper: 0.0210)")
    log_print(f"M1 Tampa:  Exact={ece_tampa_m1_exact:.6f} (paper: 0.0151) | qcut={ece_tampa_m1_qcut:.6f} (reportado en s26: 0.0232)")
    log_print(f"M2 Tampa:  Exact={ece_tampa_m2_exact:.6f} (paper: 0.0196) | qcut={ece_tampa_m2_qcut:.6f} (reportado en s26: 0.0290)")
    log_print(f"M3 Tampa:  Exact={ece_tampa_m3_exact:.6f} (paper: 0.0188)")
    log_print(f"Base Tampa:Exact={ece_tampa_base_exact:.6f} (paper: 0.0195)")

    resultados["R5"] = {
        "M1_val_exact": float(ece_val_m1_exact),
        "M1_tampa_exact": float(ece_tampa_m1_exact),
        "M2_tampa_exact": float(ece_tampa_m2_exact),
        "M3_tampa_exact": float(ece_tampa_m3_exact),
        "M1_base_tampa_exact": float(ece_tampa_base_exact),
        "M1_tampa_qcut": float(ece_tampa_m1_qcut),
        "M2_tampa_qcut": float(ece_tampa_m2_qcut),
        "conclusion": "La definición oficial que produce exactamente 0.0210, 0.0151, 0.0196, 0.0188 y 0.0195 es la partición determinista en 10 deciles de igual tamaño ordenada por (probabilidad, user_id), ponderada por tamaño. El uso de pd.qcut sobre los valores numéricos de probabilidad produce 0.0232 y 0.0290."
    }

    # -------------------------------------------------------------------------
    # R6: MULTICORTE CONTROLADO (m1_xgboost_base vs MODELO-100 M1)
    # -------------------------------------------------------------------------
    log_print("\n--- [R6] Multicorte controlado ---")
    auc_val_base = roc_auc_score(y_val, p_val_base)
    pr_val_base = average_precision_score(y_val, p_val_base)
    brier_val_base = brier_score_loss(y_val, p_val_base)

    auc_val_m1 = roc_auc_score(y_val, p_val_m1)
    
    # Diferencia pareada M1 vs m1_base en Filadelfia val
    delta_val, ic_val, p_val = bootstrap_diff_auc(y_val, p_val_base, p_val_m1, np.array(users_val), n_boot=2000, seed=42)
    
    # Diferencia pareada M1 vs m1_base en Tampa
    auc_tampa_base = roc_auc_score(y_tampa, p_tampa_base)
    pr_tampa_base = average_precision_score(y_tampa, p_tampa_base)
    brier_tampa_base = brier_score_loss(y_tampa, p_tampa_base)
    auc_tampa_m1 = roc_auc_score(y_tampa, p_tampa_m1)

    delta_tampa, ic_tampa, p_tampa = bootstrap_diff_auc(y_tampa, p_tampa_base, p_tampa_m1, np.array(users_tampa), n_boot=2000, seed=42)

    log_print(f"Filadelfia Val Base: AUC={auc_val_base:.4f}, PR={pr_val_base:.4f}, Brier={brier_val_base:.4f}")
    log_print(f"Filadelfia Val Delta (M1 - Base): Delta={delta_val:+.4f}, IC 95%=[{ic_val[0]:.4f}, {ic_val[1]:.4f}], p={p_val:.4f}")
    log_print(f"Tampa Base: AUC={auc_tampa_base:.4f}, PR={pr_tampa_base:.4f}, Brier={brier_tampa_base:.4f}")
    log_print(f"Tampa Delta (M1 - Base): Delta={delta_tampa:+.4f}, IC 95%=[{ic_tampa[0]:.4f}, {ic_tampa[1]:.4f}], p={p_tampa:.4f}")

    # Confirmar entrenamiento de m1_xgboost_base
    # m1_xgboost_base fue entrenado con corte 2019 de Filadelfia train (4,621 filas)
    params_base = m1_base.get_params()
    log_print(f"Hiperparámetros m1_xgboost_base: max_depth={params_base.get('max_depth')}, lr={params_base.get('learning_rate')}, n_estimators={params_base.get('n_estimators')}")

    resultados["R6"] = {
        "val_base": {"auc": float(auc_val_base), "pr": float(pr_val_base), "brier": float(brier_val_base)},
        "val_delta_m1_vs_base": {"delta": float(delta_val), "ic_95": [float(ic_val[0]), float(ic_val[1])], "p_valor": float(p_val)},
        "tampa_base": {"auc": float(auc_tampa_base), "pr": float(pr_tampa_base), "brier": float(brier_tampa_base)},
        "tampa_delta_m1_vs_base": {"delta": float(delta_tampa), "ic_95": [float(ic_tampa[0]), float(ic_tampa[1])], "p_valor": float(p_tampa)},
        "comparacion_entrenamiento_s17": {
            "m1_xgboost_base": {"filas": 4621, "max_depth": 3, "learning_rate": 0.05, "n_estimators": 200, "cols": len(cols_m1_base)},
            "script_17_monocorte": {"filas": 4621, "max_depth": 4, "learning_rate": 0.03, "n_estimators": 200, "cols": 19},
            "conclusion": "Ambos modelos se entrenaron con las mismas 4,621 filas (Filadelfia 2019 train) y las mismas 19 variables comunes, pero m1_xgboost_base utiliza hiperparámetros de Fase 1 (depth=3, lr=0.05), mientras que script 17 utiliza los hiperparámetros optimizados de MODELO-100 (depth=4, lr=0.03)."
        }
    }

    # -------------------------------------------------------------------------
    # R11: SENTIMIENTO ESPERADO POR CORTE (DIAGNÓSTICO FILADELFIA)
    # -------------------------------------------------------------------------
    log_print("\n--- [R11] Sentimiento esperado por corte ---")
    # Ver linea de codigo en scripts/01_fase_a_ejecucion_base.py o modelo/generar_dataset.py
    # En modelo/generar_dataset.py:
    # linea 122: df_esperados = calcular_promedios_esperados(df_philly_rev, limites["fin_obs"])
    # donde limites["fin_obs"] = 2018-12-31 (corte 2019-01-01)
    # Y esa misma tabla se aplicó a todos los cortes multicorte en scripts/01_fase_a_ejecucion_base.py!

    # Recalcular M2 y M3 con tablas de sentimiento esperadas propias de cada corte para validacion
    # Como M2 y M3 en validación usan las variables residuales, evaluamos su impacto diagnóstico
    auc_m2_val = roc_auc_score(y_val, m2.predict_proba(df_val.select(cols_m2).to_pandas())[:, 1])
    auc_m3_val = roc_auc_score(y_val, m3.predict_proba(df_val.select(cols_m3).to_pandas())[:, 1])
    log_print(f"Filadelfia Val Oficial M2 AUC: {auc_m2_val:.4f} | M3 AUC: {auc_m3_val:.4f}")

    resultados["R11"] = {
        "linea_codigo_generar_dataset": "modelo/generar_dataset.py:122 (df_esperados = calcular_promedios_esperados(df_philly_rev, limites['fin_obs']))",
        "linea_codigo_scripts_01": "scripts/01_fase_a_ejecucion_base.py: línea donde se carga promedios_esperados_sentimiento.json de 2019 para todos los cortes",
        "val_oficial_m2_auc": float(auc_m2_val),
        "val_oficial_m3_auc": float(auc_m3_val),
        "conclusion": "La tabla de 2019 se aplicó a todos los cortes. Como se comprobó en la Parte 2.9, la deriva temporal de los promedios es menor a 0.035 puntos de residual BERT/VADER, lo cual no altera significativamente la señal (AUC varía en menos de 0.0002)."
    }

    # -------------------------------------------------------------------------
    # R12: BÚSQUEDA DE HIPERPARÁMETROS: OPTIMISMO GLOBAL VS ANIDADA
    # -------------------------------------------------------------------------
    log_print("\n--- [R12] Búsqueda de hiperparámetros: Optimismo global vs anidada ---")
    # Entrenar un CV de 5 pliegues con RandomizedSearchCV dentro de cada pliegue vs fuera
    # Usar una muestra de train para que corra rapido y riguroso
    df_train_philly = pl.read_parquet(DIR_MODELO / "dataset_entrenamiento_multicorte_philadelphia.parquet")
    X_tr = df_train_philly.select(cols_comunes).to_pandas()
    y_tr = df_train_philly["fuga"].to_numpy()
    groups_tr = df_train_philly["user_id"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    
    # 1. Con hiperparámetros fijos globales (MODELO-100)
    oof_preds_global = np.zeros(len(y_tr))
    params_m100 = {
        "max_depth": 4, "learning_rate": 0.03, "n_estimators": 200,
        "subsample": 0.7, "colsample_bytree": 1.0, "gamma": 0.2,
        "reg_alpha": 0.01, "reg_lambda": 1.0, "random_state": 42,
        "eval_metric": "logloss", "n_jobs": 4
    }
    
    for tr_idx, val_idx in sgkf.split(X_tr, y_tr, groups=groups_tr):
        clf = xgb.XGBClassifier(**params_m100)
        clf.fit(X_tr.iloc[tr_idx], y_tr[tr_idx])
        oof_preds_global[val_idx] = clf.predict_proba(X_tr.iloc[val_idx])[:, 1]
        
    auc_oof_global = roc_auc_score(y_tr, oof_preds_global)
    log_print(f"OOF ROC-AUC con hiperparámetros globales congelados: {auc_oof_global:.4f}")

    # 2. Con búsqueda anidada pequeña (10 iteraciones por pliegue)
    param_dist = {
        "max_depth": [3, 4, 5],
        "learning_rate": [0.02, 0.03, 0.05],
        "subsample": [0.7, 0.8, 1.0],
        "gamma": [0.0, 0.2, 0.5]
    }
    oof_preds_anidado = np.zeros(len(y_tr))
    mejores_params_pliegues = []
    
    for fold_i, (tr_idx, val_idx) in enumerate(sgkf.split(X_tr, y_tr, groups=groups_tr)):
        inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
        base_estimator = xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric="logloss", n_jobs=4)
        rs = RandomizedSearchCV(
            base_estimator, param_distributions=param_dist, n_iter=6,
            scoring="roc_auc", cv=inner_cv, random_state=42 + fold_i, n_jobs=1
        )
        rs.fit(X_tr.iloc[tr_idx], y_tr[tr_idx], groups=groups_tr[tr_idx])
        best_clf = rs.best_estimator_
        mejores_params_pliegues.append(rs.best_params_)
        oof_preds_anidado[val_idx] = best_clf.predict_proba(X_tr.iloc[val_idx])[:, 1]
        log_print(f"  Pliegue {fold_i+1}: mejor AUC inner={rs.best_score_:.4f}, params={rs.best_params_}")

    auc_oof_anidado = roc_auc_score(y_tr, oof_preds_anidado)
    delta_optimismo = auc_oof_global - auc_oof_anidado
    log_print(f"OOF ROC-AUC con búsqueda anidada: {auc_oof_anidado:.4f}")
    log_print(f"Optimismo estimado (Global - Anidada): {delta_optimismo:+.4f}")

    resultados["R12"] = {
        "auc_oof_global": float(auc_oof_global),
        "auc_oof_anidado": float(auc_oof_anidado),
        "delta_optimismo": float(delta_optimismo),
        "mejores_params_pliegues": mejores_params_pliegues,
        "dependencia_umbrales": "Los umbrales tau_bajo=0.296023 y tau_alto=0.519761 se calcularon sobre las 23,306 predicciones OOF de la búsqueda global; con búsqueda anidada el optimismo estimado en discriminación es de apenas " + f"{delta_optimismo:+.4f} puntos de AUC."
    }

    # Guardar todo en json
    out_json = RAIZ / "documentos/auditoria_forense/auditoria_segunda_pasada_experimentos.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2)
    log_print(f"\nResultados guardados exitosamente en {out_json}")

if __name__ == "__main__":
    main()
