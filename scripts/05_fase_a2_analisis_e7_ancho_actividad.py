import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from pathlib import Path
RAIZ = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
sys.path.insert(0, str(RAIZ))

import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import statsmodels.api as sm
import statsmodels.formula.api as smf
import xgboost as xgb
from venn_abers import VennAbers
from sklearn.model_selection import train_test_split

print("="*80)
print("EVALUACIÓN E7: ANCHO DE BANDAS FRENTE A ACTIVIDAD CONDICIONADO AL RIESGO")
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

X_val = df_val[cols_m1].to_numpy()
y_val = df_val["fuga"].to_numpy()

# 1. Ajustar MODELO-100 y generar 200 réplicas bootstrap sobre validación
clf_m100 = xgb.XGBClassifier(
    objective="binary:logistic",
    tree_method="hist",
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1,
    **params_m1
)
clf_m100.fit(X_tr, y_tr)
p_val_m100 = clf_m100.predict_proba(X_val)[:, 1]

unique_train_users = np.array(df_train["user_id"].unique(), dtype=str)
n_users_train = len(unique_train_users)
user_to_indices = df_train.groupby("user_id").indices
boot_val = np.zeros((len(df_val), 200))

print("Generando predicciones de las 200 réplicas bootstrap...")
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

p10_boot = np.percentile(boot_val, 10, axis=1)
p90_boot = np.percentile(boot_val, 90, axis=1)
ancho_boot = p90_boot - p10_boot
std_boot = np.std(boot_val, axis=1, ddof=1)

# Venn-Abers (MODELO-80)
train_users_proper, cal_users = train_test_split(list(unique_train_users), test_size=0.20, random_state=123)
set_proper = set(train_users_proper)
set_cal = set(cal_users)
df_tr_proper = df_train[df_train["user_id"].isin(set_proper)]
df_cal = df_train[df_train["user_id"].isin(set_cal)]

clf_m80 = xgb.XGBClassifier(
    objective="binary:logistic",
    tree_method="hist",
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1,
    **params_m1
)
clf_m80.fit(df_tr_proper[cols_m1].to_numpy(), df_tr_proper["fuga"].to_numpy())
p_cal_m80 = clf_m80.predict_proba(df_cal[cols_m1].to_numpy())
va = VennAbers()
va.fit(p_cal_m80, df_cal["fuga"].to_numpy())

p_val_m80_mat = clf_m80.predict_proba(X_val)
_, p0_p1_va = va.predict_proba(p_val_m80_mat)
ancho_va = p0_p1_va[:, 1] - p0_p1_va[:, 0]

df_analisis = pd.DataFrame({
    "user_id": df_val["user_id"].values,
    "p_m100": p_val_m100,
    "p_var": p_val_m100 * (1.0 - p_val_m100),
    "n_resenas": df_val["n_resenas_obs"].values,
    "log_resenas": np.log(df_val["n_resenas_obs"].values),
    "ancho_boot": ancho_boot,
    "std_boot": std_boot,
    "ancho_va": ancho_va
})

def asignar_tramo_actividad(r):
    if r == 3:
        return "3 reseñas"
    elif 4 <= r <= 5:
        return "4-5 reseñas"
    elif 6 <= r <= 10:
        return "6-10 reseñas"
    else:
        return ">10 reseñas"

df_analisis["tramo_actividad"] = df_analisis["n_resenas"].apply(asignar_tramo_actividad)
orden_tramos = ["3 reseñas", "4-5 reseñas", "6-10 reseñas", ">10 reseñas"]
df_analisis["tramo_actividad"] = pd.Categorical(df_analisis["tramo_actividad"], categories=orden_tramos, ordered=True)

# Terciles de riesgo
df_analisis["tercil_riesgo"] = pd.qcut(df_analisis["p_m100"].rank(method="first"), q=3, labels=["T1 (Bajo)", "T2 (Medio)", "T3 (Alto)"])
# Deciles de riesgo
df_analisis["decil_riesgo"] = pd.qcut(df_analisis["p_m100"].rank(method="first"), q=10, labels=[f"D{i+1}" for i in range(10)])

# -----------------------------------------------------------------------------
# A. Correlaciones Marginals vs Parciales y Tabla de Composición
# -----------------------------------------------------------------------------
print("\n--- A. Cambio de Signo: Correlación Marginal vs Parcial ---")
r_marginal = pearsonr(df_analisis["ancho_boot"], df_analisis["n_resenas"])[0]
r_marginal_log = pearsonr(df_analisis["ancho_boot"], df_analisis["log_resenas"])[0]

# Regresiones para correlación parcial controlando por p(1-p)
res_ancho = smf.ols("ancho_boot ~ p_var", data=df_analisis).fit().resid
res_n = smf.ols("n_resenas ~ p_var", data=df_analisis).fit().resid
res_logn = smf.ols("log_resenas ~ p_var", data=df_analisis).fit().resid

r_parcial = pearsonr(res_ancho, res_n)[0]
r_parcial_log = pearsonr(res_ancho, res_logn)[0]

# Bootstrap B=2000 para IC de r_parcial
n_val = len(df_analisis)
np.random.seed(42)
boot_r_parcial = []
boot_r_marginal = []
for _ in range(2000):
    b_idx = np.random.choice(n_val, size=n_val, replace=True)
    boot_r_marginal.append(pearsonr(df_analisis["ancho_boot"].iloc[b_idx], df_analisis["n_resenas"].iloc[b_idx])[0])
    boot_r_parcial.append(pearsonr(res_ancho.iloc[b_idx], res_n.iloc[b_idx])[0])

ci_r_marginal = np.percentile(boot_r_marginal, [2.5, 97.5])
ci_r_parcial = np.percentile(boot_r_parcial, [2.5, 97.5])

print(f"Correlación marginal ancho vs n_resenas:       r = {r_marginal:.4f} [IC 95%: {ci_r_marginal[0]:.4f}, {ci_r_marginal[1]:.4f}]")
print(f"Correlación marginal ancho vs log(n_resenas):  r = {r_marginal_log:.4f}")
print(f"Correlación parcial ancho vs n_resenas | p(1-p): r = {r_parcial:.4f} [IC 95%: {ci_r_parcial[0]:.4f}, {ci_r_parcial[1]:.4f}]")
print(f"Correlación parcial ancho vs log(n_resenas) | p(1-p): r = {r_parcial_log:.4f}")

# Tabla de composición del riesgo por tramo de actividad
tabla_contingencia = pd.crosstab(df_analisis["tercil_riesgo"], df_analisis["tramo_actividad"], margins=True)
tabla_pct_columna = pd.crosstab(df_analisis["tercil_riesgo"], df_analisis["tramo_actividad"], normalize="columns") * 100

print("\nTabla de Composición del Riesgo por Tramo de Actividad (Conteos):")
print(tabla_contingencia)
print("\nPorcentaje de cada tercil dentro de cada tramo (% por columna):")
print(tabla_pct_columna.round(2))

# -----------------------------------------------------------------------------
# B. Correlación Ancho vs log(n_resenas) DENTRO de cada Tercil de Riesgo
# -----------------------------------------------------------------------------
print("\n--- B. Correlación Ancho vs log(n_resenas) DENTRO de cada Tercil ---")
correlaciones_terciles = []

for tercil in ["T1 (Bajo)", "T2 (Medio)", "T3 (Alto)"]:
    sub = df_analisis[df_analisis["tercil_riesgo"] == tercil]
    n_sub = len(sub)
    r_sub = pearsonr(sub["ancho_boot"], sub["log_resenas"])[0]
    
    # Bootstrap B=2000 dentro del tercil
    np.random.seed(42)
    boot_r_sub = []
    for _ in range(2000):
        b_sub_idx = np.random.choice(n_sub, size=n_sub, replace=True)
        boot_r_sub.append(pearsonr(sub["ancho_boot"].iloc[b_sub_idx], sub["log_resenas"].iloc[b_sub_idx])[0])
    
    ci_sub = np.percentile(boot_r_sub, [2.5, 97.5])
    signo = "Positivo (+)" if r_sub > 0 else "Negativo (-)"
    
    correlaciones_terciles.append({
        "Tercil": tercil,
        "n": n_sub,
        "r (ancho vs log_resenas)": r_sub,
        "IC 95% Inf": ci_sub[0],
        "IC 95% Sup": ci_sub[1],
        "Signo": signo,
        "¿Excluye 0?": bool(ci_sub[0] > 0 or ci_sub[1] < 0)
    })
    print(f"{tercil}: r = {r_sub:+.4f} [IC 95%: {ci_sub[0]:+.4f}, {ci_sub[1]:+.4f}] -> {signo}")

df_corr_terciles = pd.DataFrame(correlaciones_terciles)

# -----------------------------------------------------------------------------
# C. Hipótesis de Densidad Local de Entrenamiento
# -----------------------------------------------------------------------------
print("\n--- C. Hipótesis de Densidad Local de Entrenamiento ---")
# Predecir sobre entrenamiento para clasificar las 23,306 filas en los 10 deciles de MODELO-100
p_tr_m100 = clf_m100.predict_proba(X_tr)[:, 1]
# Obtener los cortes de los deciles a partir de validación (o de la función cuantil de entrenamiento)
cortes_deciles = np.percentile(p_tr_m100, np.linspace(0, 100, 11))
# Asignar tramo a train
df_train_dens = pd.DataFrame({
    "p_m100": p_tr_m100,
    "n_resenas": df_train["n_resenas_obs"].values
})
df_train_dens["tramo_actividad"] = df_train_dens["n_resenas"].apply(asignar_tramo_actividad)
df_train_dens["decil_riesgo"] = pd.qcut(df_train_dens["p_m100"].rank(method="first"), q=10, labels=[f"D{i+1}" for i in range(10)])

# Matriz de densidad de entrenamiento: filas de train por celda
densidad_tr_matriz = pd.crosstab(df_train_dens["decil_riesgo"], df_train_dens["tramo_actividad"])
print("\nMatriz de densidad local en entrenamiento (conteo de filas en train por celda):")
print(densidad_tr_matriz)

# Para cada usuario de validación, buscar su densidad local
def get_densidad_local(row):
    return densidad_tr_matriz.loc[row["decil_riesgo"], row["tramo_actividad"]]

df_analisis["densidad_local_train"] = df_analisis.apply(get_densidad_local, axis=1)
df_analisis["log_densidad"] = np.log(df_analisis["densidad_local_train"])

# Correlación de Spearman entre log(densidad local) y std_boot controlando por p(1-p)
# Residuos de ranking
rank_log_dens = df_analisis["log_densidad"].rank()
rank_std = df_analisis["std_boot"].rank()
rank_pvar = df_analisis["p_var"].rank()

res_rank_dens = sm.OLS(rank_log_dens, sm.add_constant(rank_pvar)).fit().resid
res_rank_std = sm.OLS(rank_std, sm.add_constant(rank_pvar)).fit().resid

r_spearman_parcial = pearsonr(res_rank_dens, res_rank_std)[0]

# Bootstrap B=2000 para IC de Spearman parcial
np.random.seed(42)
boot_spearman_parcial = []
for _ in range(2000):
    b_idx = np.random.choice(n_val, size=n_val, replace=True)
    boot_spearman_parcial.append(pearsonr(res_rank_dens.iloc[b_idx], res_rank_std.iloc[b_idx])[0])

ci_spearman_parcial = np.percentile(boot_spearman_parcial, [2.5, 97.5])

print(f"\nCorrelación parcial de Spearman entre log(densidad local) y std_boot | p(1-p):")
print(f"  rho = {r_spearman_parcial:+.4f} [IC 95%: {ci_spearman_parcial[0]:+.4f}, {ci_spearman_parcial[1]:+.4f}]")
print(f"  ¿Excluye 0?: {ci_spearman_parcial[0] > 0 or ci_spearman_parcial[1] < 0}")

# -----------------------------------------------------------------------------
# D. Comparación Integral para Venn-Abers (Evidencia Mixta)
# -----------------------------------------------------------------------------
print("\n--- D. Venn-Abers: OLS HC3 vs Correlación Parcial ---")
ols_va = smf.ols("ancho_va ~ p_var + log_resenas + p_var:log_resenas", data=df_analisis).fit(cov_type="HC3")
print(ols_va.summary().tables[1])

res_ancho_va = smf.ols("ancho_va ~ p_var", data=df_analisis).fit().resid
r_parcial_va = pearsonr(res_ancho_va, res_n)[0]

np.random.seed(42)
boot_r_va = []
for _ in range(2000):
    b_idx = np.random.choice(n_val, size=n_val, replace=True)
    boot_r_va.append(pearsonr(res_ancho_va.iloc[b_idx], res_n.iloc[b_idx])[0])

ci_r_va = np.percentile(boot_r_va, [2.5, 97.5])
print(f"\nCorrelación parcial Venn-Abers ancho vs n_resenas | p(1-p):")
print(f"  r = {r_parcial_va:+.4f} [IC 95%: {ci_r_va[0]:+.4f}, {ci_r_va[1]:+.4f}] (Incluye 0: {ci_r_va[0] <= 0 <= ci_r_va[1]})")

# Guardar resultados completos de E7
resultados_e7 = {
    "r_marginal": float(r_marginal),
    "ci_r_marginal": [float(ci_r_marginal[0]), float(ci_r_marginal[1])],
    "r_parcial": float(r_parcial),
    "ci_r_parcial": [float(ci_r_parcial[0]), float(ci_r_parcial[1])],
    "composicion_actividad_conteo": tabla_contingencia.to_dict(),
    "composicion_actividad_pct": tabla_pct_columna.to_dict(),
    "correlaciones_terciles": df_corr_terciles.to_dict(orient="records"),
    "spearman_densidad": {
        "rho": float(r_spearman_parcial),
        "ci_rho": [float(ci_spearman_parcial[0]), float(ci_spearman_parcial[1])]
    },
    "va_ols_params": {k: float(v) for k, v in ols_va.params.items()},
    "va_ols_pvalues": {k: float(v) for k, v in ols_va.pvalues.items()},
    "va_r_parcial": float(r_parcial_va),
    "va_ci_r_parcial": [float(ci_r_va[0]), float(ci_r_va[1])]
}

with open(DIR_SALIDA / "resultados_e7_ancho_actividad.json", "w", encoding="utf-8") as f:
    json.dump(resultados_e7, f, indent=2)

print(f"\nResultados guardados en: {DIR_SALIDA / 'resultados_e7_ancho_actividad.json'}")
