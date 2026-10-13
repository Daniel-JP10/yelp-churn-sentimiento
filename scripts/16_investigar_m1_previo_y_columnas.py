import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from pathlib import Path

raiz = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
dir_modelos = raiz / "data/processed/modelo/modelos_entrenados"

# 1. Cargar m1_xgboost_base_columnas.json
with open(dir_modelos / "m1_xgboost_base_columnas.json", "r", encoding="utf-8") as f:
    meta_cols = json.load(f)
cols_previas = meta_cols["columnas"]

# 2. Columnas usadas en script 09
cols_m1_script09 = [
    'n_resenas_obs', 'n_meses_obs', 'n_negocios_obs',
    'stars_media_obs', 'stars_std_obs', 'stars_min_obs', 'stars_max_obs',
    'stars_primera_obs', 'stars_ultima_obs', 'pendiente_stars_obs',
    'stars_delta_obs', 'dias_activo_obs', 'recencia_dias_obs',
    'n_resenas_previas', 'antiguedad_primera_resena_dias',
    'intervalo_medio_resenas_dias_obs', 'cadencia_mensual_obs',
    'ratio_negocios_unicos_obs', 'ratio_obs_vs_total'
]

print("=== COMPARACIÓN DE ORDEN DE COLUMNAS ===")
print("Posición | Columna en m1_xgboost_base_columnas.json | Columna en script 09")
print("-" * 75)
for i in range(19):
    c_prev = cols_previas[i]
    c_s09 = cols_m1_script09[i]
    igual = (c_prev == c_s09)
    print(f"  {i+1:2d}     | {c_prev:35s} | {c_s09:30s} {'OK' if igual else 'DIFERENTE'}")

# 3. Cargar datos de Tampa
df_tampa = pd.read_parquet(raiz / "data/processed/modelo/dataset_prueba_tampa.parquet")
y_tampa = df_tampa["fuga"].to_numpy().astype(int)

# 4. Evaluar m1_xgboost_base con columnas del script 09 (desalineadas)
mod_prev = joblib.load(dir_modelos / "m1_xgboost_base.joblib")
p_desalineado = mod_prev.predict_proba(df_tampa[cols_m1_script09].to_numpy())[:, 1]
auc_desalineado = roc_auc_score(y_tampa, p_desalineado)

# 5. Evaluar m1_xgboost_base con columnas alineadas
p_alineado = mod_prev.predict_proba(df_tampa[cols_previas].to_numpy())[:, 1]
auc_alineado = roc_auc_score(y_tampa, p_alineado)
pr_alineado = average_precision_score(y_tampa, p_alineado)
brier_alineado = brier_score_loss(y_tampa, p_alineado)

print("\n=== RENDIMIENTO DE M1 PREVIO EN TAMPA ===")
print(f"Desalineado (script 09): ROC-AUC = {auc_desalineado:.4f}")
print(f"Alineado por nombre:    ROC-AUC = {auc_alineado:.4f} | PR-AUC = {pr_alineado:.4f} | Brier = {brier_alineado:.4f}")

# 6. Comparar con M0 (logística 2 variables) si existe
if (dir_modelos / "m0_logistica.joblib").exists():
    with open(dir_modelos / "m0_logistica_columnas.json", "r", encoding="utf-8") as f:
        cols_m0 = json.load(f)["columnas"]
    m0 = joblib.load(dir_modelos / "m0_logistica.joblib")
    p_m0 = m0.predict_proba(df_tampa[cols_m0].to_numpy())[:, 1]
    print(f"M0 logística ({cols_m0}): ROC-AUC = {roc_auc_score(y_tampa, p_m0):.4f}")
