import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from pathlib import Path
RAIZ = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
sys.path.insert(0, str(RAIZ))

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import xgboost as xgb
from venn_abers import VennAbers

print("="*80)
print("DIAGNÓSTICO E4: TABLA DE FIABILIDAD VENN-ABERS Y SUMAS DE DECILES")
print("="*80)

# Cargar datasets
df_train = pd.read_parquet(RAIZ / "data/processed/modelo/dataset_entrenamiento_multicorte_philadelphia.parquet")
df_comp = pd.read_parquet(RAIZ / "data/processed/modelo/dataset_multicorte_philadelphia_completo.parquet")
df_val = df_comp[(df_comp["corte"] == "2019-01-01") & (df_comp["split"] == "val")].copy().reset_index(drop=True)

print(f"Filas en validación: {len(df_val)}")
print(f"Fugas reales en validación: {df_val['fuga'].sum()}")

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

# 1. Ajustar MODELO-80 y Venn-Abers exactamente como en Fase A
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

X_val_m1 = df_val[cols_m1].to_numpy()
p_val_m80_mat = clf_m80.predict_proba(X_val_m1)
p_val_m80_raw = p_val_m80_mat[:, 1]

p_prime_va, p0_p1_va = va.predict_proba(p_val_m80_mat)
p_cal_va = p_prime_va[:, 1]

df_val_eval = pd.DataFrame({
    "user_id": df_val["user_id"].values,
    "fuga": df_val["fuga"].values,
    "p_m80_raw": p_val_m80_raw,
    "p_cal_va": p_cal_va
})

# 2. Diagnóstico de por qué dio 475 en el script previo:
# En el script previo se hizo:
# df_temp = pd.DataFrame({"p": p_pred, "y": y_true})
# df_temp["decil"] = pd.qcut(df_temp["p"].rank(method="first"), q=10, labels=[f"D{i+1}" for i in range(10)])
# Veamos qué dio eso:
df_prev = pd.DataFrame({"p": p_cal_va, "y": df_val["fuga"].values})
df_prev["decil"] = pd.qcut(df_prev["p"].rank(method="first"), q=10, labels=[f"D{i+1}" for i in range(10)])
fugas_prev = df_prev.groupby("decil", observed=True)["y"].sum()
print("\nFugas por decil en el cálculo previo (con p_cal_va rankeado por orden de índice):")
print(fugas_prev.to_dict())
print(f"Suma de fugas previo: {fugas_prev.sum()}")

# 3. Nueva regla E4a: ordenar por predicción de MODELO-80 con desempate documentado
# Regla documentada: ordenar de forma ascendente por ('p_m80_raw', 'user_id')
# Al estar ordenado por la predicción continua de MODELO-80 y desempatado por user_id,
# la partición en 10 bloques de 117 usuarios es estrictamente determinista y biunívoca.
df_val_eval = df_val_eval.sort_values(by=["p_m80_raw", "user_id"], ascending=[True, True]).reset_index(drop=True)
df_val_eval["decil_m80_estable"] = [f"D{(i // 117) + 1}" for i in range(len(df_val_eval))]

tabla_va_estable = []
for d, grp in df_val_eval.groupby("decil_m80_estable", observed=True):
    n_k = len(grp)
    fugas_k = grp["fuga"].sum()
    tasa_real_k = grp["fuga"].mean()
    p_pred_va_mean = grp["p_cal_va"].mean()
    p_pred_raw_mean = grp["p_m80_raw"].mean()
    err_abs = abs(p_pred_va_mean - tasa_real_k)
    tabla_va_estable.append({
        "Decil": d,
        "n": n_k,
        "Fugas": fugas_k,
        "Tasa Real (%)": tasa_real_k * 100,
        "Pred VA (%)": p_pred_va_mean * 100,
        "Pred M80 Raw (%)": p_pred_raw_mean * 100,
        "Error Abs VA (pp)": err_abs * 100,
        "Error con Signo VA (pp)": (p_pred_va_mean - tasa_real_k) * 100,
        "Error Relativo con Signo VA (%)": ((p_pred_va_mean - tasa_real_k) / tasa_real_k * 100) if tasa_real_k > 0 else 0.0
    })

df_tabla_va_estable = pd.DataFrame(tabla_va_estable)
print("\nTabla de fiabilidad regenerada Venn-Abers (MODELO-80) con desempate estable:")
print(df_tabla_va_estable.to_string(index=False))
print(f"Total usuarios: {df_tabla_va_estable['n'].sum()} | Total fugas: {df_tabla_va_estable['Fugas'].sum()}")

# Cálculo de ECE de Venn-Abers:
# Anterior reportado en Fase A: 3.27 pp
# Cálculo exacto ponderado (pesos iguales 1/10):
ece_va_ponderado = (df_tabla_va_estable["Error Abs VA (pp)"].sum()) / 10.0
print(f"\nECE Venn-Abers recalculado (media errores absolutos): {ece_va_ponderado:.2f} pp ({ece_va_ponderado/100:.4f})")

# 4. Revisión de sumas en TODAS las demás tablas de deciles del reporte anterior:
# Cargar resultados_fase_a.json
with open(RAIZ / "data/processed/modelo/resultados_fase_a.json", "r", encoding="utf-8") as f:
    res_a = json.load(f)

tablas_verif = {
    "MODELO-100 Crudo (A1b / A3d)": res_a["a1"]["tabla_deciles_m100"],
    "Bootstrap (A2b)": res_a["a2"]["tabla_deciles"],
    "MODELO-100 Isotónico (A6d)": res_a["a3"]["iso"]["tabla_fiab"],
    "Venn-Abers Anterior (A3d)": res_a["a3"]["va"]["tabla_fiab"],
    "Venn-Abers Corregido (E4)": df_tabla_va_estable.to_dict(orient="records")
}

resumen_verif = []
for nombre, tb in tablas_verif.items():
    n_tot = sum(row.get("n", 117) for row in tb)
    if "Fugas" in tb[0]:
        fugas_tot = sum(row["Fugas"] for row in tb)
    elif "Tasa real (%)" in tb[0]:
        fugas_tot = sum(round(row["n"] * row["Tasa real (%)"] / 100) for row in tb)
    else:
        fugas_tot = "N/A"
    
    cuadra_n = (n_tot == 1170)
    cuadra_fugas = (fugas_tot == 477) if fugas_tot != "N/A" else True
    
    resumen_verif.append({
        "Tabla": nombre,
        "Suma n": n_tot,
        "¿n = 1,170?": "Sí" if cuadra_n else "No",
        "Suma Fugas": fugas_tot,
        "¿Fugas = 477?": "Sí" if cuadra_fugas else "No",
        "Discrepancia": f"{fugas_tot - 477:+d}" if (fugas_tot != "N/A" and fugas_tot != 477) else "0"
    })

df_resumen_verif = pd.DataFrame(resumen_verif)
print("\nRevisión de verificación de sumas de deciles en todas las tablas:")
print(df_resumen_verif.to_string(index=False))

# Guardar diagnóstico
DIR_SCRATCH = RAIZ / "data/processed/modelo"
df_tabla_va_estable.to_csv(DIR_SCRATCH / "tabla_fiabilidad_venn_abers_corregida.csv", index=False)
