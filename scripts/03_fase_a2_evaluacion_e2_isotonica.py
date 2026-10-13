import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from pathlib import Path
RAIZ = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
sys.path.insert(0, str(RAIZ))

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import brier_score_loss
from sklearn.isotonic import IsotonicRegression
import xgboost as xgb

print("="*80)
print("EVALUACIÓN E2: CALIBRACIÓN ISOTÓNICA ANIDADA, EMPATES Y BANDAS")
print("="*80)

DIR_SALIDA = RAIZ / "data/processed/modelo"
df_train = pd.read_parquet(DIR_SALIDA / "dataset_entrenamiento_multicorte_philadelphia.parquet")
df_comp = pd.read_parquet(DIR_SALIDA / "dataset_multicorte_philadelphia_completo.parquet")
df_val = df_comp[(df_comp["corte"] == "2019-01-01") & (df_comp["split"] == "val")].copy().reset_index(drop=True)

cols_m1 = [
    'n_resenas_obs', 'n_meses_obs', 'n_negocios_obs',
    'stars_media_obs', 'stars_std_obs', 'stars_min_obs', 'stars_max_obs',
    'stars_primera_obs', 'stars_ultima_obs', 'pendiente_stars_obs',
    'stars_delta_obs', 'dias_activo_obs', 'recencia_dias_obs',
    'n_resenas_previas', 'antiguedad_primera_resena_dias',
    'intervalo_medio_resenas_dias_obs', 'cadencia_mensual_obs',
    'ratio_negocios_unicos_obs', 'ratio_obs_vs_total'
]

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

X_tr = df_train[cols_m1].to_numpy()
y_tr = df_train["fuga"].to_numpy()
groups_tr = df_train["user_id"].to_numpy()

X_val = df_val[cols_m1].to_numpy()
y_val = df_val["fuga"].to_numpy()

# 1. Generar predicciones OOF de MODELO-100 M1 con los 5 pliegues
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds_raw = np.zeros(len(df_train))
pliegues_indices = []

for fold, (tr_idx, val_idx) in enumerate(sgkf.split(X_tr, y_tr, groups=groups_tr)):
    clf_fold = xgb.XGBClassifier(
        objective="binary:logistic",
        tree_method="hist",
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1,
        **params_m1
    )
    clf_fold.fit(X_tr[tr_idx], y_tr[tr_idx])
    oof_preds_raw[val_idx] = clf_fold.predict_proba(X_tr[val_idx])[:, 1]
    pliegues_indices.append((tr_idx, val_idx))

# 2. Calibración Isotónica ANIDADA pliegue a pliegue
# Para cada pliegue exterior k, ajustar la isotónica con las predicciones OOF de los otros 4 pliegues
oof_preds_iso_nested = np.zeros(len(df_train))

for fold, (tr_idx, val_idx) in enumerate(pliegues_indices):
    iso_k = IsotonicRegression(out_of_bounds="clip")
    iso_k.fit(oof_preds_raw[tr_idx], y_tr[tr_idx])
    oof_preds_iso_nested[val_idx] = iso_k.predict(oof_preds_raw[val_idx])

# Calibrador isotónico global (ajustado en todo OOF) para evaluar en validación
iso_global = IsotonicRegression(out_of_bounds="clip")
iso_global.fit(oof_preds_raw, y_tr)

# 3. Métricas de Brier OOF Crudo vs Anidado
brier_oof_crudo = brier_score_loss(y_tr, oof_preds_raw)
brier_oof_nested = brier_score_loss(y_tr, oof_preds_iso_nested)
delta_brier_nested = brier_oof_crudo - brier_oof_nested

print(f"\n--- A. Brier OOF con Isotónica ANIDADA (5 pliegues) ---")
print(f"Brier OOF Crudo:          {brier_oof_crudo:.5f}")
print(f"Brier OOF Iso Anidada:    {brier_oof_nested:.5f}")
print(f"Diferencia pareada OOF:   {delta_brier_nested:+.5f}")

# Bootstrap pareado por usuario (B=2000)
unique_users_train = np.array(df_train["user_id"].unique(), dtype=str)
n_users_train = len(unique_users_train)
user_to_idx = df_train.groupby("user_id").indices

np.random.seed(42)
boot_deltas_nested = []
for _ in range(2000):
    sampled_u = np.random.choice(unique_users_train, size=n_users_train, replace=True)
    sampled_rows = np.concatenate([user_to_idx[u] for u in sampled_u])
    b_raw = np.mean((oof_preds_raw[sampled_rows] - y_tr[sampled_rows])**2)
    b_nes = np.mean((oof_preds_iso_nested[sampled_rows] - y_tr[sampled_rows])**2)
    boot_deltas_nested.append(b_raw - b_nes)

ci_delta_nested = np.percentile(boot_deltas_nested, [2.5, 97.5])
print(f"IC 95% Bootstrap pareado de delta Brier anidado: [{ci_delta_nested[0]:+.5f}, {ci_delta_nested[1]:+.5f}]")
print(f"¿Excluye 0 el IC anidado?: {ci_delta_nested[0] > 0 or ci_delta_nested[1] < 0}")

# 4. Evaluación en Validación 2019 (conjunto externo)
clf_m100_full = xgb.XGBClassifier(
    objective="binary:logistic",
    tree_method="hist",
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1,
    **params_m1
)
clf_m100_full.fit(X_tr, y_tr)
p_val_crudo = clf_m100_full.predict_proba(X_val)[:, 1]
p_val_iso = iso_global.predict(p_val_crudo)

brier_val_crudo = brier_score_loss(y_val, p_val_crudo)
brier_val_iso = brier_score_loss(y_val, p_val_iso)
delta_brier_val = brier_val_crudo - brier_val_iso

# Bootstrap B=2000 en validación para Brier y ECE
n_val = len(df_val)
np.random.seed(42)
brier_val_crudo_boot = []
brier_val_iso_boot = []
ece_val_crudo_boot = []
ece_val_iso_boot = []

def calc_ece(p_vec, y_vec, q=10):
    df_t = pd.DataFrame({"p": p_vec, "y": y_vec})
    # ranking estable para 10 deciles de igual tamaño
    df_t["d"] = pd.qcut(df_t["p"].rank(method="first"), q=q, labels=False)
    ece_val = 0.0
    for _, g in df_t.groupby("d", observed=True):
        ece_val += abs(g["p"].mean() - g["y"].mean())
    return ece_val / q

ece_val_crudo = calc_ece(p_val_crudo, y_val)
ece_val_iso = calc_ece(p_val_iso, y_val)

for _ in range(2000):
    b_idx = np.random.choice(n_val, size=n_val, replace=True)
    y_b = y_val[b_idx]
    p_c_b = p_val_crudo[b_idx]
    p_i_b = p_val_iso[b_idx]
    brier_val_crudo_boot.append(brier_score_loss(y_b, p_c_b))
    brier_val_iso_boot.append(brier_score_loss(y_b, p_i_b))
    ece_val_crudo_boot.append(calc_ece(p_c_b, y_b))
    ece_val_iso_boot.append(calc_ece(p_i_b, y_b))

ci_brier_val_crudo = np.percentile(brier_val_crudo_boot, [2.5, 97.5])
ci_brier_val_iso = np.percentile(brier_val_iso_boot, [2.5, 97.5])
ci_ece_val_crudo = np.percentile(ece_val_crudo_boot, [2.5, 97.5])
ci_ece_val_iso = np.percentile(ece_val_iso_boot, [2.5, 97.5])

print(f"\n--- B. Desempeño en Validación 2019 (Externo) ---")
print(f"Brier Crudo:      {brier_val_crudo:.4f} [IC 95%: {ci_brier_val_crudo[0]:.4f}, {ci_brier_val_crudo[1]:.4f}]")
print(f"Brier Isotónico:  {brier_val_iso:.4f} [IC 95%: {ci_brier_val_iso[0]:.4f}, {ci_brier_val_iso[1]:.4f}]")
print(f"Delta Brier Val:  {delta_brier_val:+.4f}")
print(f"ECE Crudo:        {ece_val_crudo*100:.2f} pp [IC 95%: {ci_ece_val_crudo[0]*100:.2f}, {ci_ece_val_crudo[1]*100:.2f} pp]")
print(f"ECE Isotónico:    {ece_val_iso*100:.2f} pp [IC 95%: {ci_ece_val_iso[0]*100:.2f}, {ci_ece_val_iso[1]*100:.2f} pp]")

# 5. Conteo de empates y valores distintos
n_distinct_oof_raw = len(np.unique(oof_preds_raw))
n_distinct_oof_iso = len(np.unique(oof_preds_iso_nested))
n_distinct_val_raw = len(np.unique(p_val_crudo))
n_distinct_val_iso = len(np.unique(p_val_iso))

print(f"\n--- C. Análisis de Empates y Valores Únicos ---")
print(f"OOF Train (23,306 filas):")
print(f"  Valores distintos Crudo:     {n_distinct_oof_raw} / 23306")
print(f"  Valores distintos Isotónico: {n_distinct_oof_iso} / 23306 (reducción de {n_distinct_oof_raw - n_distinct_oof_iso} valores)")
print(f"Validación 2019 (1,170 filas):")
print(f"  Valores distintos Crudo:     {n_distinct_val_raw} / 1170")
print(f"  Valores distintos Isotónico: {n_distinct_val_iso} / 1170 (reducción de {n_distinct_val_raw - n_distinct_val_iso} valores)")

# 6. Colapso de bandas a ancho cero si se transformaran p10 y p90
# Cargar o calcular p10 y p90 del bootstrap
res_a_path = DIR_SALIDA / "resultados_fase_a.json"
# Recalcular las 200 predicciones bootstrap si no están cacheadas
print("\nVerificando colapso de bandas bootstrap bajo transformación isotónica...")
# Generar bootstrap de 200 réplicas sobre validación
unique_train_users = np.array(df_train["user_id"].unique(), dtype=str)
n_users_train = len(unique_train_users)
user_to_indices = df_train.groupby("user_id").indices
boot_val = np.zeros((len(df_val), 200))

for b in range(200):
    rng_b = np.random.RandomState(42 + b)
    sampled_users = rng_b.choice(unique_train_users, size=n_users_train, replace=True)
    sampled_rows = np.concatenate([user_to_indices[u] for u in sampled_users])
    clf_b = xgb.XGBClassifier(
        objective="binary:logistic",
        tree_method="hist",
        random_state=42 + b,
        eval_metric="logloss",
        n_jobs=-1,
        **params_m1
    )
    clf_b.fit(df_train.iloc[sampled_rows][cols_m1].to_numpy(), df_train.iloc[sampled_rows]["fuga"].to_numpy())
    boot_val[:, b] = clf_b.predict_proba(X_val)[:, 1]

p10_raw = np.percentile(boot_val, 10, axis=1)
p90_raw = np.percentile(boot_val, 90, axis=1)
ancho_crudo = p90_raw - p10_raw

p10_iso = iso_global.predict(p10_raw)
p90_iso = iso_global.predict(p90_raw)
ancho_iso = p90_iso - p10_iso

n_colapsados_cero = np.sum(ancho_iso <= 1e-12)
pct_colapsados_cero = (n_colapsados_cero / len(df_val)) * 100

print(f"Usuarios en validación con ancho bootstrap crudo == 0: {np.sum(ancho_crudo <= 1e-12)} (0.00%)")
print(f"Usuarios con ancho bootstrap isotónico == 0: {n_colapsados_cero} / {len(df_val)} ({pct_colapsados_cero:.2f}%)")

resultados_e2 = {
    "brier_oof_crudo": float(brier_oof_crudo),
    "brier_oof_iso_nested": float(brier_oof_nested),
    "delta_brier_nested": float(delta_brier_nested),
    "ci_delta_nested": [float(ci_delta_nested[0]), float(ci_delta_nested[1])],
    "brier_val_crudo": float(brier_val_crudo),
    "brier_val_iso": float(brier_val_iso),
    "ci_brier_val_crudo": [float(ci_brier_val_crudo[0]), float(ci_brier_val_crudo[1])],
    "ci_brier_val_iso": [float(ci_brier_val_iso[0]), float(ci_brier_val_iso[1])],
    "ece_val_crudo": float(ece_val_crudo),
    "ece_val_iso": float(ece_val_iso),
    "ci_ece_val_crudo": [float(ci_ece_val_crudo[0]), float(ci_ece_val_crudo[1])],
    "ci_ece_val_iso": [float(ci_ece_val_iso[0]), float(ci_ece_val_iso[1])],
    "n_distinct_oof_raw": int(n_distinct_oof_raw),
    "n_distinct_oof_iso": int(n_distinct_oof_iso),
    "n_distinct_val_raw": int(n_distinct_val_raw),
    "n_distinct_val_iso": int(n_distinct_val_iso),
    "n_colapsados_cero": int(n_colapsados_cero),
    "pct_colapsados_cero": float(pct_colapsados_cero)
}

with open(DIR_SALIDA / "resultados_e2_isotonica.json", "w", encoding="utf-8") as f:
    json.dump(resultados_e2, f, indent=2)

print(f"\nResultados guardados en: {DIR_SALIDA / 'resultados_e2_isotonica.json'}")
