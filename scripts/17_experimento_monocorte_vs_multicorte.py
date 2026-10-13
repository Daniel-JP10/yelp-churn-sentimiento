import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import xgboost as xgb
from pathlib import Path

raiz = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
dir_modelos = raiz / "data/processed/modelo/modelos_entrenados"
dir_salida = raiz / "data/processed/modelo"

# 1. Cargar datasets de Filadelfia
df_comp = pd.read_parquet(dir_salida / "dataset_multicorte_philadelphia_completo.parquet")
df_train_multi = pd.read_parquet(dir_salida / "dataset_entrenamiento_multicorte_philadelphia.parquet")

# Filas de validación de Filadelfia (corte 2019, split == 'val')
df_val_2019 = df_comp[(df_comp["corte"] == "2019-01-01") & (df_comp["split"] == "val")].copy().reset_index(drop=True)

# Filas de entrenamiento monocorte (corte 2019, split == 'train')
df_train_mono_2019 = df_comp[(df_comp["corte"] == "2019-01-01") & (df_comp["split"] == "train")].copy().reset_index(drop=True)

print(f"Filas de validación 2019: {len(df_val_2019)}")
print(f"Filas train monocorte 2019: {len(df_train_mono_2019)}")
print(f"Filas train multicorte (5 cortes): {len(df_train_multi)}")

# Variables comunes M1 (19)
cols_m1 = [
    'n_resenas_obs', 'n_meses_obs', 'n_negocios_obs',
    'stars_media_obs', 'stars_std_obs', 'stars_min_obs', 'stars_max_obs',
    'stars_primera_obs', 'stars_ultima_obs', 'pendiente_stars_obs',
    'stars_delta_obs', 'dias_activo_obs', 'recencia_dias_obs',
    'n_resenas_previas', 'antiguedad_primera_resena_dias',
    'intervalo_medio_resenas_dias_obs', 'cadencia_mensual_obs',
    'ratio_negocios_unicos_obs', 'ratio_obs_vs_total'
]

# Hiperparámetros congelados de M1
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

# 2. Entrenar modelo monocorte 2019
X_tr_mono = df_train_mono_2019[cols_m1].to_numpy()
y_tr_mono = df_train_mono_2019["fuga"].to_numpy().astype(int)

clf_mono = xgb.XGBClassifier(
    objective="binary:logistic",
    tree_method="hist",
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1,
    **params_m1
)
clf_mono.fit(X_tr_mono, y_tr_mono)

# Inferencia en validación de Filadelfia
X_val = df_val_2019[cols_m1].to_numpy()
y_val = df_val_2019["fuga"].to_numpy().astype(int)

p_val_mono = clf_mono.predict_proba(X_val)[:, 1]

# 3. Cargar MODELO-100 M1 (multicorte) e inferir en validación de Filadelfia
clf_multi = xgb.XGBClassifier()
clf_multi.load_model(str(dir_modelos / "modelo_100_m1.json"))
p_val_multi = clf_multi.predict_proba(X_val)[:, 1]

# Métricas puntuales
auc_mono = roc_auc_score(y_val, p_val_mono)
pr_mono = average_precision_score(y_val, p_val_mono)
brier_mono = brier_score_loss(y_val, p_val_mono)

auc_multi = roc_auc_score(y_val, p_val_multi)
pr_multi = average_precision_score(y_val, p_val_multi)
brier_multi = brier_score_loss(y_val, p_val_multi)

# Bootstrap pareado en validación (B=2000, semilla 42)
B = 2000
rng = np.random.RandomState(42)
n_val = len(y_val)
idx_boot = rng.choice(n_val, size=(B, n_val), replace=True)

diff_auc = np.zeros(B)
diff_pr = np.zeros(B)
diff_brier = np.zeros(B)

boot_auc_mono = np.zeros(B)
boot_auc_multi = np.zeros(B)

for b in range(B):
    idx = idx_boot[b]
    yb = y_val[idx]
    
    auc_m = roc_auc_score(yb, p_val_multi[idx])
    auc_o = roc_auc_score(yb, p_val_mono[idx])
    boot_auc_multi[b] = auc_m
    boot_auc_mono[b] = auc_o
    diff_auc[b] = auc_m - auc_o
    
    pr_m = average_precision_score(yb, p_val_multi[idx])
    pr_o = average_precision_score(yb, p_val_mono[idx])
    diff_pr[b] = pr_m - pr_o
    
    br_m = brier_score_loss(yb, p_val_multi[idx])
    br_o = brier_score_loss(yb, p_val_mono[idx])
    diff_brier[b] = br_m - br_o

p_val_diff_auc = 2.0 * min(np.mean(diff_auc <= 0), np.mean(diff_auc >= 0))

print("\n=== COMPARACIÓN EN VALIDACIÓN DE FILADELFIA (N=1,170) ===")
print(f"Modelo Monocorte 2019 (N_train={len(df_train_mono_2019)}):")
print(f"  ROC-AUC:  {auc_mono:.4f} [IC 95%: {np.percentile(boot_auc_mono, 2.5):.4f}, {np.percentile(boot_auc_mono, 97.5):.4f}]")
print(f"  PR-AUC:   {pr_mono:.4f}")
print(f"  Brier:    {brier_mono:.4f}")

print(f"\nMODELO-100 M1 Multicorte (N_train={len(df_train_multi)}):")
print(f"  ROC-AUC:  {auc_multi:.4f} [IC 95%: {np.percentile(boot_auc_multi, 2.5):.4f}, {np.percentile(boot_auc_multi, 97.5):.4f}]")
print(f"  PR-AUC:   {pr_multi:.4f}")
print(f"  Brier:    {brier_multi:.4f}")

print(f"\nDiferencia Pareada (Multicorte - Monocorte):")
print(f"  Delta ROC-AUC: {auc_multi - auc_mono:+.4f} [IC 95%: {np.percentile(diff_auc, 2.5):+.4f}, {np.percentile(diff_auc, 97.5):+.4f}] (p = {p_val_diff_auc:.4f})")
print(f"  Delta PR-AUC:  {pr_multi - pr_mono:+.4f} [IC 95%: {np.percentile(diff_pr, 2.5):+.4f}, {np.percentile(diff_pr, 97.5):+.4f}]")
print(f"  Delta Brier:   {brier_multi - brier_mono:+.4f} [IC 95%: {np.percentile(diff_brier, 2.5):+.4f}, {np.percentile(diff_brier, 97.5):+.4f}]")
