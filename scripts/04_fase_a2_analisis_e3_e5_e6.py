import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from pathlib import Path
RAIZ = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
sys.path.insert(0, str(RAIZ))

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
import xgboost as xgb
from venn_abers import VennAbers

print("="*80)
print("EVALUACIÓN E3, E5 Y E6: UMBRALES, TABLAS CON SIGNO Y CONTEO DE CELDAS")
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

# -----------------------------------------------------------------------------
# 1. VERIFICACIÓN E3: RECALCULAR PERCENTILES 30 Y 70 OOF CRUDOS
# -----------------------------------------------------------------------------
print("\n--- 1. Verificación E3: Percentiles 30 y 70 OOF crudos ---")
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds_raw = np.zeros(len(df_train))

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

tau_bajo_recalc = float(np.percentile(oof_preds_raw, 30))
tau_alto_recalc = float(np.percentile(oof_preds_raw, 70))

tau_bajo_v1 = 0.296023
tau_alto_v1 = 0.519761

print(f"tau_bajo recalculado: {tau_bajo_recalc:.6f} vs v1: {tau_bajo_v1:.6f} (Dif: {abs(tau_bajo_recalc - tau_bajo_v1):.8f})")
print(f"tau_alto recalculado: {tau_alto_recalc:.6f} vs v1: {tau_alto_v1:.6f} (Dif: {abs(tau_alto_recalc - tau_alto_v1):.8f})")
coinciden_umbrales = (round(tau_bajo_recalc, 6) == tau_bajo_v1) and (round(tau_alto_recalc, 6) == tau_alto_v1)
print(f"¿Coinciden a 6 decimales exactos?: {coinciden_umbrales}")

if not coinciden_umbrales:
    raise ValueError(f"Discrepancia en umbrales: tau_bajo={tau_bajo_recalc}, tau_alto={tau_alto_recalc}")

# -----------------------------------------------------------------------------
# 2. EVALUACIÓN E5: TABLAS DE FIABILIDAD CON SIGNO
# -----------------------------------------------------------------------------
print("\n--- 2. Tablas de Fiabilidad con Signo (E5) ---")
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

# Wilson score interval helper
def wilson_ci(k, n, z=1.95996):
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2 * n)) / denom
    margin = (z / denom) * np.sqrt((p * (1.0 - p) / n) + (z**2) / (4.0 * n**2))
    return max(0.0, center - margin), min(1.0, center + margin)

# A. Tabla MODELO-100 Crudo con signo
df_val_m100 = pd.DataFrame({
    "user_id": df_val["user_id"].values,
    "fuga": y_val,
    "p": p_val_m100
})
# Desempate estable por predicción y user_id
df_val_m100 = df_val_m100.sort_values(by=["p", "user_id"], ascending=[True, True]).reset_index(drop=True)
df_val_m100["decil"] = [f"D{(i // 117) + 1}" for i in range(len(df_val_m100))]

tabla_m100_signo = []
for d, grp in df_val_m100.groupby("decil", observed=True):
    n_k = len(grp)
    fugas_k = grp["fuga"].sum()
    tasa_real_k = grp["fuga"].mean()
    p_k = grp["p"].mean()
    err_signo_pp = (p_k - tasa_real_k) * 100
    err_rel_signo_pct = ((p_k - tasa_real_k) / tasa_real_k * 100) if tasa_real_k > 0 else 0.0
    err_abs_pp = abs(p_k - tasa_real_k) * 100
    ci_low, ci_high = wilson_ci(fugas_k, n_k)
    
    tabla_m100_signo.append({
        "Decil": d,
        "n": n_k,
        "Fugas": fugas_k,
        "Tasa real (%)": tasa_real_k * 100,
        "IC Wilson 95% Inf (%)": ci_low * 100,
        "IC Wilson 95% Sup (%)": ci_high * 100,
        "Ancho Wilson (pp)": (ci_high - ci_low) * 100,
        "Predicción (%)": p_k * 100,
        "Error abs (pp)": err_abs_pp,
        "Error con signo (pp)": err_signo_pp,
        "Error relativo con signo (%)": err_rel_signo_pct,
        "Dirección": "Sobreestimado (+)" if err_signo_pp > 0 else ("Subestimado (-)" if err_signo_pp < 0 else "Exacto")
    })

df_tabla_m100_signo = pd.DataFrame(tabla_m100_signo)
print("\nTabla de Fiabilidad MODELO-100 Crudo con Signo:")
print(df_tabla_m100_signo.to_string(index=False))

# B. Tabla Venn-Abers (MODELO-80) con signo y desempate estable
unique_train_users = np.array(df_train["user_id"].unique(), dtype=str)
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
y_cal = df_cal["fuga"].to_numpy()

va = VennAbers()
va.fit(p_cal_m80, y_cal)

p_val_m80_mat = clf_m80.predict_proba(X_val)
p_val_m80_raw = p_val_m80_mat[:, 1]
p_prime_va, _ = va.predict_proba(p_val_m80_mat)
p_cal_va = p_prime_va[:, 1]

df_val_va = pd.DataFrame({
    "user_id": df_val["user_id"].values,
    "fuga": y_val,
    "p_raw": p_val_m80_raw,
    "p_va": p_cal_va
})
df_val_va = df_val_va.sort_values(by=["p_raw", "user_id"], ascending=[True, True]).reset_index(drop=True)
df_val_va["decil"] = [f"D{(i // 117) + 1}" for i in range(len(df_val_va))]

tabla_va_signo = []
for d, grp in df_val_va.groupby("decil", observed=True):
    n_k = len(grp)
    fugas_k = grp["fuga"].sum()
    tasa_real_k = grp["fuga"].mean()
    p_k = grp["p_va"].mean()
    err_signo_pp = (p_k - tasa_real_k) * 100
    err_rel_signo_pct = ((p_k - tasa_real_k) / tasa_real_k * 100) if tasa_real_k > 0 else 0.0
    err_abs_pp = abs(p_k - tasa_real_k) * 100
    ci_low, ci_high = wilson_ci(fugas_k, n_k)
    
    tabla_va_signo.append({
        "Decil": d,
        "n": n_k,
        "Fugas": fugas_k,
        "Tasa real (%)": tasa_real_k * 100,
        "IC Wilson 95% Inf (%)": ci_low * 100,
        "IC Wilson 95% Sup (%)": ci_high * 100,
        "Ancho Wilson (pp)": (ci_high - ci_low) * 100,
        "Predicción VA (%)": p_k * 100,
        "Error abs (pp)": err_abs_pp,
        "Error con signo (pp)": err_signo_pp,
        "Error relativo con signo (%)": err_rel_signo_pct,
        "Dirección": "Sobreestimado (+)" if err_signo_pp > 0 else ("Subestimado (-)" if err_signo_pp < 0 else "Exacto")
    })

df_tabla_va_signo = pd.DataFrame(tabla_va_signo)
print("\nTabla de Fiabilidad Venn-Abers (MODELO-80) con Signo:")
print(df_tabla_va_signo.to_string(index=False))

# Resúmenes de errores con signo
print("\n--- Resumen de Errores con Signo MODELO-100 ---")
m100_sobre = df_tabla_m100_signo[df_tabla_m100_signo["Error con signo (pp)"] > 0]
m100_sub = df_tabla_m100_signo[df_tabla_m100_signo["Error con signo (pp)"] < 0]
print(f"Deciles sobreestimados (+): {m100_sobre['Decil'].tolist()}")
for _, r in m100_sobre.iterrows():
    print(f"  {r['Decil']}: Pred={r['Predicción (%)']:.2f}%, Real={r['Tasa real (%)']:.2f}% -> Error con signo: {r['Error con signo (pp)']:+0.2f} pp ({r['Error relativo con signo (%)']:+0.2f}%)")
print(f"Deciles subestimados (-): {m100_sub['Decil'].tolist()}")
for _, r in m100_sub.iterrows():
    print(f"  {r['Decil']}: Pred={r['Predicción (%)']:.2f}%, Real={r['Tasa real (%)']:.2f}% -> Error con signo: {r['Error con signo (pp)']:+0.2f} pp ({r['Error relativo con signo (%)']:+0.2f}%)")
print(f"Suma algebraica de errores con signo (MODELO-100): {df_tabla_m100_signo['Error con signo (pp)'].sum():+0.2f} pp")
print(f"Media algebraica de error con signo: {df_tabla_m100_signo['Error con signo (pp)'].mean():+0.2f} pp")

print("\n--- Resumen de Errores con Signo Venn-Abers ---")
va_sobre = df_tabla_va_signo[df_tabla_va_signo["Error con signo (pp)"] > 0]
va_sub = df_tabla_va_signo[df_tabla_va_signo["Error con signo (pp)"] < 0]
print(f"Deciles sobreestimados (+): {va_sobre['Decil'].tolist()}")
print(f"Deciles subestimados (-): {va_sub['Decil'].tolist()}")
print(f"Suma algebraica de errores con signo (Venn-Abers): {df_tabla_va_signo['Error con signo (pp)'].sum():+0.2f} pp")
print(f"Media algebraica de error con signo: {df_tabla_va_signo['Error con signo (pp)'].mean():+0.2f} pp")

# -----------------------------------------------------------------------------
# 3. CONTEO EXACTO DE CELDAS (E6): DECIL x TRAMO DE ACTIVIDAD
# -----------------------------------------------------------------------------
print("\n--- 3. Conteo Exacto de Celdas Decil x Actividad (E6) ---")
def asignar_tramo_actividad(r):
    if r == 3:
        return "3 reseñas"
    elif 4 <= r <= 5:
        return "4-5 reseñas"
    elif 6 <= r <= 10:
        return "6-10 reseñas"
    else:
        return ">10 reseñas"

df_val_act = pd.DataFrame({
    "user_id": df_val["user_id"].values,
    "p_m100": p_val_m100,
    "n_resenas": df_val["n_resenas_obs"].values
})
# Desempate estable
df_val_act = df_val_act.sort_values(by=["p_m100", "user_id"], ascending=[True, True]).reset_index(drop=True)
df_val_act["decil"] = [f"D{(i // 117) + 1}" for i in range(len(df_val_act))]
df_val_act["tramo_actividad"] = df_val_act["n_resenas"].apply(asignar_tramo_actividad)

orden_tramos = ["3 reseñas", "4-5 reseñas", "6-10 reseñas", ">10 reseñas"]
orden_deciles = [f"D{i+1}" for i in range(10)]

matriz_celdas = pd.crosstab(
    df_val_act["decil"],
    df_val_act["tramo_actividad"]
).reindex(index=orden_deciles, columns=orden_tramos, fill_value=0)

print("\nMatriz 10 deciles x 4 tramos de actividad:")
print(matriz_celdas.to_string())

celdas_menores_30 = []
celdas_mayores_igual_30 = []

for dec in orden_deciles:
    for tramo in orden_tramos:
        n_c = matriz_celdas.loc[dec, tramo]
        if n_c < 30:
            celdas_menores_30.append((dec, tramo, n_c))
        else:
            celdas_mayores_igual_30.append((dec, tramo, n_c))

print(f"\nTotal celdas: {len(celdas_menores_30) + len(celdas_mayores_igual_30)}")
print(f"Celdas con n < 30:  {len(celdas_menores_30)}")
print(f"Celdas con n >= 30: {len(celdas_mayores_igual_30)}")

print("\nLista de las 21 celdas con n < 30:")
for dec, tramo, n_c in celdas_menores_30:
    print(f"  - {dec} x {tramo}: n = {n_c}")

print("\nLista de las 19 celdas con n >= 30:")
for dec, tramo, n_c in celdas_mayores_igual_30:
    print(f"  - {dec} x {tramo}: n = {n_c}")

# Guardar resultados
resultados_e3_e5_e6 = {
    "tau_bajo": tau_bajo_recalc,
    "tau_alto": tau_alto_recalc,
    "tabla_m100_signo": df_tabla_m100_signo.to_dict(orient="records"),
    "tabla_va_signo": df_tabla_va_signo.to_dict(orient="records"),
    "conteo_celdas": {
        "n_menor_30": len(celdas_menores_30),
        "n_mayor_igual_30": len(celdas_mayores_igual_30),
        "celdas_menor_30": [f"{c[0]} x {c[1]} (n={c[2]})" for c in celdas_menores_30],
        "celdas_mayor_igual_30": [f"{c[0]} x {c[1]} (n={c[2]})" for c in celdas_mayores_igual_30],
        "matriz": matriz_celdas.to_dict()
    }
}

with open(DIR_SALIDA / "resultados_e3_e5_e6.json", "w", encoding="utf-8") as f:
    json.dump(resultados_e3_e5_e6, f, indent=2)

print(f"\nResultados guardados en: {DIR_SALIDA / 'resultados_e3_e5_e6.json'}")
