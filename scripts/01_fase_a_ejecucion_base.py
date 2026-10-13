import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from pathlib import Path
RAIZ = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
sys.path.insert(0, str(RAIZ))

import os
import json
import hashlib
import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr
from scipy.special import logit, expit
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.isotonic import IsotonicRegression
import xgboost as xgb
from venn_abers import VennAbers

DIR_SALIDA = (RAIZ / "data" / "processed" / "modelo").resolve()
DIR_MODELOS = (DIR_SALIDA / "modelos_entrenados").resolve()
DIR_MODELOS.mkdir(parents=True, exist_ok=True)

print("="*80)
print("EJECUCIÓN BASE FASE A (REGISTRO HISTÓRICO)")
print("="*80)

RANDOM_STATE = 42
df_train = pd.read_parquet(DIR_SALIDA / "dataset_entrenamiento_multicorte_philadelphia.parquet")
df_comp = pd.read_parquet(DIR_SALIDA / "dataset_multicorte_philadelphia_completo.parquet")
df_val_2019 = df_comp[(df_comp["corte"] == "2019-01-01") & (df_comp["split"] == "val")].copy().reset_index(drop=True)

cols_m1 = [
    'n_resenas_obs', 'n_meses_obs', 'n_negocios_obs',
    'stars_media_obs', 'stars_std_obs', 'stars_min_obs', 'stars_max_obs',
    'stars_primera_obs', 'stars_ultima_obs', 'pendiente_stars_obs',
    'stars_delta_obs', 'dias_activo_obs', 'recencia_dias_obs',
    'n_resenas_previas', 'antiguedad_primera_resena_dias',
    'intervalo_medio_resenas_dias_obs', 'cadencia_mensual_obs',
    'ratio_negocios_unicos_obs', 'ratio_obs_vs_total'
]

cols_vader_12 = sorted([c for c in df_train.columns if c.startswith('vader_')])
cols_bert_12 = sorted([c for c in df_train.columns if c.startswith('bert_')])

cols_m2 = cols_m1 + cols_vader_12
cols_m3 = cols_m1 + cols_bert_12

params_m1 = {
    "learning_rate": 0.03,
    "max_depth": 4,
    "n_estimators": 200,
    "min_child_weight": 3,
    "gamma": 0.2,
    "reg_alpha": 0.01,
    "reg_lambda": 1.0,
    "subsample": 0.7,
    "colsample_bytree": 1.0
}

params_m2 = params_m1.copy()
params_m3 = {
    "learning_rate": 0.03,
    "max_depth": 3,
    "n_estimators": 200,
    "min_child_weight": 10,
    "gamma": 2.0,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "subsample": 0.7,
    "colsample_bytree": 1.0
}

print(f"Dataset de entrenamiento multicorte: {len(df_train)} filas.")
print(f"Dataset de validación corte 2019: {len(df_val_2019)} filas.")
print("Script base preservado para trazabilidad de la Fase A.")
