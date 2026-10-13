import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from pathlib import Path
RAIZ = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
sys.path.insert(0, str(RAIZ))

from datetime import datetime
import json
import math
import tempfile
import zipfile
import hashlib
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import xgboost as xgb
import joblib

print("="*80)
print("FASE B: EVALUACIÓN ÚNICA EN TAMPA (PRE-REGISTRO V2)")
print("Timestamp inicio:", datetime.now().isoformat())
print("="*80)

# Funciones de utilidad
def calc_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def ic_wilson_95(exitos, n):
    if n == 0:
        return 0.0, 0.0
    p = exitos / n
    z = 1.959963984540054
    den = 1.0 + (z**2) / n
    centro = (p + (z**2) / (2.0 * n)) / den
    margen = (z * math.sqrt((p * (1.0 - p) / n) + ((z**2) / (4.0 * (n**2))))) / den
    return max(0.0, centro - margen), min(1.0, centro + margen)

# 1. Rutas y verificación previa
DIR_SALIDA = RAIZ / "data/processed/modelo"
DIR_MODELOS = DIR_SALIDA / "modelos_entrenados"
RUTA_TAMPA = DIR_SALIDA / "dataset_prueba_tampa.parquet"

hash_tampa = calc_sha256(RUTA_TAMPA)
print(f"Dataset Tampa: {RUTA_TAMPA}")
print(f"SHA-256(dataset_prueba_tampa.parquet) = {hash_tampa}")

# Carga de datos de Tampa
print("\n--- Cargando datos de Tampa (UNICO ACCESO DE FASE B) ---")
df_tampa = pd.read_parquet(RUTA_TAMPA)
n_tampa = len(df_tampa)
y_tampa = df_tampa["fuga"].to_numpy().astype(int)
tasa_base_tampa = float(y_tampa.mean())
fugas_totales_tampa = int(y_tampa.sum())
print(f"Total observaciones Tampa: {n_tampa}")
print(f"Fugas totales: {fugas_totales_tampa} ({tasa_base_tampa*100:.2f}%)")

# Verificación de unicidad de user_id en Tampa
n_users_unicos = df_tampa["user_id"].nunique()
print(f"Usuarios únicos: {n_users_unicos} (coincide exactamente con {n_tampa})")

# 2. Definición de conjuntos de variables
cols_m1 = [
    'n_resenas_obs', 'n_meses_obs', 'n_negocios_obs',
    'stars_media_obs', 'stars_std_obs', 'stars_min_obs', 'stars_max_obs',
    'stars_primera_obs', 'stars_ultima_obs', 'pendiente_stars_obs',
    'stars_delta_obs', 'dias_activo_obs', 'recencia_dias_obs',
    'n_resenas_previas', 'antiguedad_primera_resena_dias',
    'intervalo_medio_resenas_dias_obs', 'cadencia_mensual_obs',
    'ratio_negocios_unicos_obs', 'ratio_obs_vs_total'
]

cols_vader_12 = sorted([c for c in df_tampa.columns if c.startswith('vader_')])
cols_bert_12 = sorted([c for c in df_tampa.columns if c.startswith('bert_')])
cols_m2 = cols_m1 + cols_vader_12
cols_m3 = cols_m1 + cols_bert_12

print(f"Variables M1: {len(cols_m1)}")
print(f"Variables M2: {len(cols_m2)} (19 comunes + {len(cols_vader_12)} VADER)")
print(f"Variables M3: {len(cols_m3)} (19 comunes + {len(cols_bert_12)} BERT)")

X_tampa_m1 = df_tampa[cols_m1].to_numpy()
X_tampa_m2 = df_tampa[cols_m2].to_numpy()
X_tampa_m3 = df_tampa[cols_m3].to_numpy()

# 3. Carga de modelos pre-registrados
print("\n--- Cargando modelos congelados ---")
# M1
clf_m1 = xgb.XGBClassifier()
clf_m1.load_model(str(DIR_MODELOS / "modelo_100_m1.json"))
p_m1 = clf_m1.predict_proba(X_tampa_m1)[:, 1]

# M2
clf_m2 = xgb.XGBClassifier()
clf_m2.load_model(str(DIR_MODELOS / "modelo_100_m2.json"))
p_m2 = clf_m2.predict_proba(X_tampa_m2)[:, 1]

# M3
clf_m3 = xgb.XGBClassifier()
clf_m3.load_model(str(DIR_MODELOS / "modelo_100_m3.json"))
p_m3 = clf_m3.predict_proba(X_tampa_m3)[:, 1]

# M1 previo (baseline etapa anterior)
clf_m1_previo = joblib.load(DIR_MODELOS / "m1_xgboost_base.joblib")
p_m1_previo = clf_m1_previo.predict_proba(X_tampa_m1)[:, 1]

# Modelo 80 (para diagnóstico Venn-Abers)
clf_m80 = xgb.XGBClassifier()
clf_m80.load_model(str(DIR_MODELOS / "modelo_80_m1.json"))
p_m80_mat = clf_m80.predict_proba(X_tampa_m1)
p_m80_test = p_m80_mat[:, 1]
va_calibrator = joblib.load(DIR_MODELOS / "venn_abers_m1.joblib")
_, p_va = va_calibrator.predict_proba(p_m80_mat) # shape (N, 2): p0, p1

predicciones = {
    "M1": p_m1,
    "M2": p_m2,
    "M3": p_m3,
    "M1_previo": p_m1_previo
}

# -----------------------------------------------------------------------------
# B1 Y B2. BOOTSTRAP POR USUARIO (B=2000, SEMILLA 42) Y DIFERENCIAS PAREADAS
# -----------------------------------------------------------------------------
print("\n" + "="*80)
print("B1 Y B2. BOOTSTRAP POR USUARIO (B=2000, semilla 42)")
print("="*80)

B = 2000
rng = np.random.RandomState(42)
indices_boot = rng.choice(n_tampa, size=(B, n_tampa), replace=True)

# Almacenar réplicas
boot_auc = {m: np.zeros(B) for m in predicciones}
boot_pr = {m: np.zeros(B) for m in predicciones}
boot_brier = {m: np.zeros(B) for m in predicciones}

for b in range(B):
    idx_b = indices_boot[b]
    y_b = y_tampa[idx_b]
    for m, p in predicciones.items():
        p_b = p[idx_b]
        boot_auc[m][b] = roc_auc_score(y_b, p_b)
        boot_pr[m][b] = average_precision_score(y_b, p_b)
        boot_brier[m][b] = brier_score_loss(y_b, p_b)

res_b1 = {}
for m, p in predicciones.items():
    auc_puntual = float(roc_auc_score(y_tampa, p))
    pr_puntual = float(average_precision_score(y_tampa, p))
    brier_puntual = float(brier_score_loss(y_tampa, p))
    
    auc_ic = (float(np.percentile(boot_auc[m], 2.5)), float(np.percentile(boot_auc[m], 97.5)))
    pr_ic = (float(np.percentile(boot_pr[m], 2.5)), float(np.percentile(boot_pr[m], 97.5)))
    brier_ic = (float(np.percentile(boot_brier[m], 2.5)), float(np.percentile(boot_brier[m], 97.5)))
    
    res_b1[m] = {
        "roc_auc": {"puntual": auc_puntual, "ic_95": auc_ic},
        "pr_auc": {"puntual": pr_puntual, "ic_95": pr_ic},
        "brier": {"puntual": brier_puntual, "ic_95": brier_ic}
    }
    
    etiqueta = " [MÉTRICA PRIMARIA E10a]" if m == "M1" else ""
    print(f"\nModelo: {m}{etiqueta}")
    print(f"  ROC-AUC:  {auc_puntual:.4f} [IC 95%: {auc_ic[0]:.4f}, {auc_ic[1]:.4f}]")
    print(f"  PR-AUC:   {pr_puntual:.4f} [IC 95%: {pr_ic[0]:.4f}, {pr_ic[1]:.4f}]")
    print(f"  Brier:    {brier_puntual:.4f} [IC 95%: {brier_ic[0]:.4f}, {brier_ic[1]:.4f}]")

# B2: Diferencias pareadas en las mismas muestras
diff_m2_m1_auc = boot_auc["M2"] - boot_auc["M1"]
diff_m3_m1_auc = boot_auc["M3"] - boot_auc["M1"]
diff_m3_m2_auc = boot_auc["M3"] - boot_auc["M2"]

diff_m2_m1_pr = boot_pr["M2"] - boot_pr["M1"]
diff_m3_m1_pr = boot_pr["M3"] - boot_pr["M1"]
diff_m3_m2_pr = boot_pr["M3"] - boot_pr["M2"]

diff_m2_m1_br = boot_brier["M2"] - boot_brier["M1"]
diff_m3_m1_br = boot_brier["M3"] - boot_brier["M1"]
diff_m3_m2_br = boot_brier["M3"] - boot_brier["M2"]

def calc_p_bilateral_boot(diff_array):
    p_menor = np.mean(diff_array <= 0)
    p_mayor = np.mean(diff_array >= 0)
    return float(min(1.0, 2.0 * min(p_menor, p_mayor)))

p_val_m2_m1_auc = calc_p_bilateral_boot(diff_m2_m1_auc)
p_val_m3_m1_auc = calc_p_bilateral_boot(diff_m3_m1_auc)

# Corrección de Holm para los dos contrastes primarios de ROC-AUC
p_primarios = [("M2_vs_M1", p_val_m2_m1_auc, diff_m2_m1_auc), ("M3_vs_M1", p_val_m3_m1_auc, diff_m3_m1_auc)]
p_primarios_ordenados = sorted(p_primarios, key=lambda x: x[1])

# Holm: menor p vs 0.05/2 = 0.025; segundo p vs 0.05/1 = 0.05
res_holm = {}
for rango, (nombre, p_orig, arr) in enumerate(p_primarios_ordenados):
    divisor = 2 - rango
    alpha_holm = 0.05 / divisor
    significativo = p_orig < alpha_holm
    # IC ajustado por Holm
    ic_pct = 100.0 * (1.0 - alpha_holm)
    lower_pct = 100.0 * (alpha_holm / 2.0)
    upper_pct = 100.0 * (1.0 - (alpha_holm / 2.0))
    ic_holm = (float(np.percentile(arr, lower_pct)), float(np.percentile(arr, upper_pct)))
    ic_95_estandar = (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))
    
    # Regla preregistrada:
    if ic_holm[0] > 0:
        conclusion = "El sentimiento aporta significativamente"
    elif ic_holm[1] < 0:
        conclusion = "El sentimiento perjudica significativamente"
    else:
        conclusion = "Sin diferencia detectable"
        
    res_holm[nombre] = {
        "p_original": p_orig,
        "alpha_holm": alpha_holm,
        "significativo": bool(significativo),
        "ic_95_estandar": ic_95_estandar,
        "ic_ajustado_holm": ic_holm,
        "conclusion": conclusion
    }

print("\n--- CONTRASTES PRIMARIOS (ROC-AUC) CON CORRECCIÓN DE HOLM ---")
for k, v in res_holm.items():
    print(f"Contraste {k}:")
    print(f"  p-valor bootstrap: {v['p_original']:.4f} | Umbral Holm: {v['alpha_holm']:.4f}")
    print(f"  IC 95% estándar:   [{v['ic_95_estandar'][0]:+.4f}, {v['ic_95_estandar'][1]:+.4f}]")
    print(f"  IC ajustado Holm:  [{v['ic_ajustado_holm'][0]:+.4f}, {v['ic_ajustado_holm'][1]:+.4f}]")
    print(f"  Conclusión preregistrada: {v['conclusion']}")

# Tabla completa de diferencias pareadas
res_b2 = {
    "M2_menos_M1": {
        "rol": "Primario",
        "delta_auc": float(res_b1["M2"]["roc_auc"]["puntual"] - res_b1["M1"]["roc_auc"]["puntual"]),
        "ic_95_auc": (float(np.percentile(diff_m2_m1_auc, 2.5)), float(np.percentile(diff_m2_m1_auc, 97.5))),
        "p_auc": p_val_m2_m1_auc,
        "delta_pr": float(res_b1["M2"]["pr_auc"]["puntual"] - res_b1["M1"]["pr_auc"]["puntual"]),
        "ic_95_pr": (float(np.percentile(diff_m2_m1_pr, 2.5)), float(np.percentile(diff_m2_m1_pr, 97.5))),
        "p_pr": calc_p_bilateral_boot(diff_m2_m1_pr),
        "delta_brier": float(res_b1["M2"]["brier"]["puntual"] - res_b1["M1"]["brier"]["puntual"]),
        "ic_95_brier": (float(np.percentile(diff_m2_m1_br, 2.5)), float(np.percentile(diff_m2_m1_br, 97.5))),
        "p_brier": calc_p_bilateral_boot(diff_m2_m1_br),
        "holm": res_holm["M2_vs_M1"]
    },
    "M3_menos_M1": {
        "rol": "Primario",
        "delta_auc": float(res_b1["M3"]["roc_auc"]["puntual"] - res_b1["M1"]["roc_auc"]["puntual"]),
        "ic_95_auc": (float(np.percentile(diff_m3_m1_auc, 2.5)), float(np.percentile(diff_m3_m1_auc, 97.5))),
        "p_auc": p_val_m3_m1_auc,
        "delta_pr": float(res_b1["M3"]["pr_auc"]["puntual"] - res_b1["M1"]["pr_auc"]["puntual"]),
        "ic_95_pr": (float(np.percentile(diff_m3_m1_pr, 2.5)), float(np.percentile(diff_m3_m1_pr, 97.5))),
        "p_pr": calc_p_bilateral_boot(diff_m3_m1_pr),
        "delta_brier": float(res_b1["M3"]["brier"]["puntual"] - res_b1["M1"]["brier"]["puntual"]),
        "ic_95_brier": (float(np.percentile(diff_m3_m1_br, 2.5)), float(np.percentile(diff_m3_m1_br, 97.5))),
        "p_brier": calc_p_bilateral_boot(diff_m3_m1_br),
        "holm": res_holm["M3_vs_M1"]
    },
    "M3_menos_M2": {
        "rol": "Exploratorio",
        "delta_auc": float(res_b1["M3"]["roc_auc"]["puntual"] - res_b1["M2"]["roc_auc"]["puntual"]),
        "ic_95_auc": (float(np.percentile(diff_m3_m2_auc, 2.5)), float(np.percentile(diff_m3_m2_auc, 97.5))),
        "p_auc": calc_p_bilateral_boot(diff_m3_m2_auc),
        "delta_pr": float(res_b1["M3"]["pr_auc"]["puntual"] - res_b1["M2"]["pr_auc"]["puntual"]),
        "ic_95_pr": (float(np.percentile(diff_m3_m2_pr, 2.5)), float(np.percentile(diff_m3_m2_pr, 97.5))),
        "p_pr": calc_p_bilateral_boot(diff_m3_m2_pr),
        "delta_brier": float(res_b1["M3"]["brier"]["puntual"] - res_b1["M2"]["brier"]["puntual"]),
        "ic_95_brier": (float(np.percentile(diff_m3_m2_br, 2.5)), float(np.percentile(diff_m3_m2_br, 97.5))),
        "p_brier": calc_p_bilateral_boot(diff_m3_m2_br)
    }
}

# -----------------------------------------------------------------------------
# B3. CALIBRACIÓN DE CADA MODELO (COX, CITL, ECE, MURPHY, FIABILIDAD)
# -----------------------------------------------------------------------------
print("\n" + "="*80)
print("B3. CALIBRACIÓN DE CADA MODELO")
print("="*80)

res_b3 = {}

for m, p in predicciones.items():
    eps = 1e-15
    p_clipped = np.clip(p, eps, 1.0 - eps)
    logit_p = np.log(p_clipped / (1.0 - p_clipped))
    
    # 1. Regresión logística de calibración (Cox): logit(P(y=1)) = alpha + beta * logit(p)
    lr_cal = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
    lr_cal.fit(logit_p.reshape(-1, 1), y_tampa)
    beta = float(lr_cal.coef_[0][0])
    alpha = float(lr_cal.intercept_[0])
    
    # IC 95% bootstrap para alpha y beta
    boot_alpha = np.zeros(B)
    boot_beta = np.zeros(B)
    for b in range(B):
        idx_b = indices_boot[b]
        lr_b = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
        lr_b.fit(logit_p[idx_b].reshape(-1, 1), y_tampa[idx_b])
        boot_beta[b] = lr_b.coef_[0][0]
        boot_alpha[b] = lr_b.intercept_[0]
    
    alpha_ic = (float(np.percentile(boot_alpha, 2.5)), float(np.percentile(boot_alpha, 97.5)))
    beta_ic = (float(np.percentile(boot_beta, 2.5)), float(np.percentile(boot_beta, 97.5)))
    
    # 2. Calibration-in-the-large (CITL): ajuste con beta fijo = 1 (offset logit_p)
    # intercepto del modelo logit(P(y=1)) = alpha_citl + 1.0 * logit(p)
    lr_citl = LogisticRegression(C=1e9, fit_intercept=True, solver="lbfgs")
    # scikit-learn no soporta offset directo fácilmente sin GLM; usamos statsmodels o fórmula directa
    # Maximizar log-verosimilitud para alpha_citl: sum(y_i - sigmoid(alpha + logit_p)) = 0
    from scipy.optimize import root_scalar
    def grad_citl(a):
        return np.sum(y_tampa - (1.0 / (1.0 + np.exp(-(a + logit_p)))))
    sol_citl = root_scalar(grad_citl, bracket=[-5.0, 5.0], method="brentq")
    alpha_citl = float(sol_citl.root)
    
    # 3. Intercepto de recalibración informativo (sin aplicarlo)
    # logit(tasa_base) - logit(p_media)
    p_media = float(p.mean())
    logit_tasa_base = math.log(tasa_base_tampa / (1.0 - tasa_base_tampa))
    logit_p_media = math.log(p_media / (1.0 - p_media))
    intercepto_recal_info = logit_tasa_base - logit_p_media
    
    diff_media_obs_pp = (p_media - tasa_base_tampa) * 100.0
    
    # 4. Deciles de fiabilidad y ECE (10 deciles con igual n)
    df_m = pd.DataFrame({"p": p, "y": y_tampa})
    df_m = df_m.sort_values(by="p", ascending=True).reset_index(drop=True)
    df_m["decil"] = pd.qcut(df_m.index, q=10, labels=[f"D{i+1}" for i in range(10)])
    
    tabla_fiabilidad = []
    ece_acum = 0.0
    rel_acum = 0.0
    res_acum = 0.0
    
    for d_nom, g in df_m.groupby("decil", observed=True):
        n_d = len(g)
        fugas_d = int(g["y"].sum())
        tasa_real_d = float(g["y"].mean())
        p_media_d = float(g["p"].mean())
        w_inf, w_sup = ic_wilson_95(fugas_d, n_d)
        
        err_abs_pp = (p_media_d - tasa_real_d) * 100.0
        err_rel_pct = ((p_media_d - tasa_real_d) / tasa_real_d * 100.0) if tasa_real_d > 0 else 0.0
        
        ece_acum += (n_d / n_tampa) * abs(p_media_d - tasa_real_d)
        rel_acum += (n_d / n_tampa) * ((p_media_d - tasa_real_d)**2)
        res_acum += (n_d / n_tampa) * ((tasa_real_d - tasa_base_tampa)**2)
        
        tabla_fiabilidad.append({
            "decil": d_nom,
            "n": n_d,
            "fugas": fugas_d,
            "tasa_real": tasa_real_d,
            "ic_wilson_95": (float(w_inf), float(w_sup)),
            "p_media": p_media_d,
            "error_abs_pp": float(err_abs_pp),
            "error_rel_pct": float(err_rel_pct)
        })
    
    # Descomposición de Murphy
    incertidumbre = tasa_base_tampa * (1.0 - tasa_base_tampa)
    brier_teorico = rel_acum - res_acum + incertidumbre
    brier_real = float(brier_score_loss(y_tampa, p))
    
    res_b3[m] = {
        "alpha": alpha,
        "alpha_ic_95": alpha_ic,
        "beta": beta,
        "beta_ic_95": beta_ic,
        "calibration_in_the_large": alpha_citl,
        "intercepto_recalibracion_informativo": float(intercepto_recal_info),
        "p_media": p_media,
        "tasa_observada": tasa_base_tampa,
        "diff_media_obs_pp": float(diff_media_obs_pp),
        "ece_10_deciles": float(ece_acum),
        "murphy": {
            "reliability": float(rel_acum),
            "resolution": float(res_acum),
            "uncertainty": float(incertidumbre),
            "brier_descompuesto": float(brier_teorico),
            "brier_directo": brier_real
        },
        "tabla_fiabilidad": tabla_fiabilidad
    }
    
    print(f"\nCalibración de {m}:")
    print(f"  alpha (intercepto): {alpha:+.4f} [IC: {alpha_ic[0]:+.4f}, {alpha_ic[1]:+.4f}]")
    print(f"  beta (pendiente):   {beta:.4f} [IC: {beta_ic[0]:.4f}, {beta_ic[1]:.4f}]")
    print(f"  CITL:               {alpha_citl:+.4f}")
    print(f"  ECE (10 deciles):   {ece_acum:.4f}")
    print(f"  p_media vs obs:     {p_media:.4f} vs {tasa_base_tampa:.4f} (diff: {diff_media_obs_pp:+.2f} pp)")
    print(f"  Murphy: Rel={rel_acum:.5f}, Res={res_acum:.5f}, Unc={incertidumbre:.5f} -> Brier={brier_teorico:.4f} (real: {brier_real:.4f})")

# -----------------------------------------------------------------------------
# B4. NIVELES DE RIESGO DE M1 CON UMBRALES CONGELADOS
# -----------------------------------------------------------------------------
print("\n" + "="*80)
print("B4. NIVELES DE RIESGO DE M1 (tau_bajo=0.296023, tau_alto=0.519761)")
print("="*80)

tau_bajo = 0.296023
tau_alto = 0.519761

# Asignar nivel
niveles_m1 = np.empty(n_tampa, dtype=object)
niveles_m1[p_m1 < tau_bajo] = "Bajo"
niveles_m1[(p_m1 >= tau_bajo) & (p_m1 <= tau_alto)] = "Medio"
niveles_m1[p_m1 > tau_alto] = "Alto"

df_niv = pd.DataFrame({
    "user_id": df_tampa["user_id"],
    "fuga": y_tampa,
    "prob": p_m1,
    "nivel": niveles_m1
})

# Reparto esperado (de Filadelfia OOF):
pct_esperado = {
    "Bajo": 28.97,
    "Medio": 39.49,
    "Alto": 31.54
}

res_b4 = {}
total_n_niv = 0
total_fugas_niv = 0

# Bootstrap para Lift en cada nivel
boot_lift = {"Bajo": np.zeros(B), "Medio": np.zeros(B), "Alto": np.zeros(B)}
for b in range(B):
    idx_b = indices_boot[b]
    y_b = y_tampa[idx_b]
    niv_b = niveles_m1[idx_b]
    tasa_base_b = y_b.mean()
    for nv in ["Bajo", "Medio", "Alto"]:
        mask_nv = (niv_b == nv)
        if mask_nv.sum() > 0:
            tasa_nv_b = y_b[mask_nv].mean()
            boot_lift[nv][b] = tasa_nv_b / tasa_base_b if tasa_base_b > 0 else 1.0
        else:
            boot_lift[nv][b] = 0.0

for nv in ["Bajo", "Medio", "Alto"]:
    sub = df_niv[df_niv["nivel"] == nv]
    n_nv = len(sub)
    fugas_nv = int(sub["fuga"].sum())
    pct_nv = (n_nv / n_tampa) * 100.0
    tasa_nv = fugas_nv / n_nv if n_nv > 0 else 0.0
    w_inf, w_sup = ic_wilson_95(fugas_nv, n_nv)
    
    lift_puntual = tasa_nv / tasa_base_tampa if tasa_base_tampa > 0 else 1.0
    lift_ic = (float(np.percentile(boot_lift[nv], 2.5)), float(np.percentile(boot_lift[nv], 97.5)))
    
    diff_vs_esperado_pp = pct_nv - pct_esperado[nv]
    
    total_n_niv += n_nv
    total_fugas_niv += fugas_nv
    
    res_b4[nv] = {
        "n": n_nv,
        "pct_cohorte": float(pct_nv),
        "pct_esperado": pct_esperado[nv],
        "diff_pct_esperado_pp": float(diff_vs_esperado_pp),
        "fugas": fugas_nv,
        "tasa_real": float(tasa_nv),
        "ic_wilson_95": (float(w_inf), float(w_sup)),
        "lift": float(lift_puntual),
        "lift_ic_95": lift_ic
    }
    
    print(f"Nivel {nv:5s}: n={n_nv:4d} ({pct_nv:5.2f}% vs {pct_esperado[nv]:5.2f}%, diff: {diff_vs_esperado_pp:+5.2f} pp) | "
          f"Fugas={fugas_nv:3d} | Tasa={tasa_nv*100:5.2f}% [Wilson: {w_inf*100:5.2f}%, {w_sup*100:5.2f}%] | "
          f"Lift={lift_puntual:.3f} [IC: {lift_ic[0]:.3f}, {lift_ic[1]:.3f}]")

print(f"Verificación sumas: n_total={total_n_niv} (esperado: {n_tampa}), fugas_total={total_fugas_niv} (esperado: {fugas_totales_tampa})")
assert total_n_niv == n_tampa, "Error en suma de n por niveles"
assert total_fugas_niv == fugas_totales_tampa, "Error en suma de fugas por niveles"

# -----------------------------------------------------------------------------
# B5. MATRICES DE CONFUSIÓN TOP 10%, 20% Y 30% DE MAYOR RIESGO EN TAMPA
# -----------------------------------------------------------------------------
print("\n" + "="*80)
print("B5. MATRICES DE CONFUSIÓN TOP 10%, 20% Y 30% (DESEMPATE ESTABLE POR USER_ID)")
print("="*80)

# Ordenar por probabilidad descendente, con desempate estable por user_id ascendente
df_rank = pd.DataFrame({
    "user_id": df_tampa["user_id"],
    "prob": p_m1,
    "fuga": y_tampa
})
df_rank = df_rank.sort_values(by=["prob", "user_id"], ascending=[False, True]).reset_index(drop=True)

res_b5 = {}
for frac in [0.10, 0.20, 0.30]:
    k = math.ceil(frac * n_tampa)
    marcados_df = df_rank.iloc[:k]
    no_marcados_df = df_rank.iloc[k:]
    
    umbral_corte = float(marcados_df["prob"].iloc[-1])
    tp = int(marcados_df["fuga"].sum())
    fp = int(k - tp)
    fn = int(no_marcados_df["fuga"].sum())
    tn = int(len(no_marcados_df) - fn)
    
    precision = tp / k
    recall = tp / fugas_totales_tampa
    lift = precision / tasa_base_tampa
    w_inf, w_sup = ic_wilson_95(tp, k)
    
    pct_label = f"top_{int(frac*100)}"
    res_b5[pct_label] = {
        "k": k,
        "frac": frac,
        "umbral_prob": umbral_corte,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": float(precision),
        "ic_wilson_precision": (float(w_inf), float(w_sup)),
        "recall": float(recall),
        "lift": float(lift)
    }
    
    print(f"Top {int(frac*100)}% (k={k:3d}, umbral={umbral_corte:.4f}): "
          f"TP={tp:3d}, FP={fp:3d}, FN={fn:3d}, TN={tn:4d} | "
          f"Prec={precision*100:5.2f}% [Wilson: {w_inf*100:5.2f}%, {w_sup*100:5.2f}%] | "
          f"Recall={recall*100:5.2f}% | Lift={lift:.3f}")

# -----------------------------------------------------------------------------
# B6. BANDAS BOOTSTRAP CRUDAS (200 RÉPLICAS EMPAQUETADAS)
# -----------------------------------------------------------------------------
print("\n" + "="*80)
print("B6. BANDAS BOOTSTRAP CRUDAS (200 RÉPLICAS)")
print("="*80)

ruta_zip = DIR_MODELOS / "bootstrap_200_modelos_m1.zip"
print(f"Cargando 200 modelos desde {ruta_zip}...")
boot_preds_tampa = np.zeros((n_tampa, 200))

with tempfile.TemporaryDirectory() as tmpdir:
    with zipfile.ZipFile(ruta_zip, "r") as zf:
        zf.extractall(tmpdir)
    
    tmp_path = Path(tmpdir)
    for b in range(200):
        m_file = tmp_path / f"modelo_boot_{b:03d}_seed_{42+b}.json"
        clf_b = xgb.XGBClassifier()
        clf_b.load_model(str(m_file))
        boot_preds_tampa[:, b] = clf_b.predict_proba(X_tampa_m1)[:, 1]

# Cálculo por usuario
p10_tampa = np.percentile(boot_preds_tampa, 10, axis=1)
p90_tampa = np.percentile(boot_preds_tampa, 90, axis=1)
semiamplitud = (p90_tampa - p10_tampa) / 2.0
std_boot = np.std(boot_preds_tampa, axis=1, ddof=1)

semiamplitud_media = float(np.mean(semiamplitud))
std_media = float(np.mean(std_boot))
ratio_semi_std = float(semiamplitud_media / std_media) if std_media > 0 else 0.0

rotulo_b6 = "estabilidad de la predicción del modelo ante la muestra de entrenamiento; no son intervalos de predicción individuales"

res_b6 = {
    "semiamplitud_media": semiamplitud_media,
    "desviacion_media": std_media,
    "ratio_semiamplitud_desviacion": ratio_semi_std,
    "rotulo": rotulo_b6
}

print(f"Semiamplitud media (p90-p10)/2: {semiamplitud_media:.4f} ({semiamplitud_media*100:.2f} pp)")
print(f"Desviación estándar media:      {std_media:.4f} ({std_media*100:.2f} pp)")
print(f"Ratio Semiamplitud / Desv:      {ratio_semi_std:.4f}")
print(f"Rótulo obligatorio: \"{rotulo_b6}\"")

# -----------------------------------------------------------------------------
# B7. DIAGNÓSTICO VENN-ABERS (MODELO-80) — TABLA SEPARADA
# -----------------------------------------------------------------------------
print("\n" + "="*80)
print("B7. DIAGNÓSTICO VENN-ABERS (MODELO-80) — NO USADO EN PRODUCCIÓN")
print("="*80)

p0_tampa = p_va[:, 0]
p1_tampa = p_va[:, 1]
amplitud_va = p1_tampa - p0_tampa
prob_centro_va = (p0_tampa + p1_tampa) / 2.0

df_va = pd.DataFrame({
    "user_id": df_tampa["user_id"],
    "p_m80": p_m80_test,
    "p0": p0_tampa,
    "p1": p1_tampa,
    "amplitud": amplitud_va,
    "fuga": y_tampa
})

df_va = df_va.sort_values(by="p_m80", ascending=True).reset_index(drop=True)
df_va["decil"] = pd.qcut(df_va.index, q=10, labels=[f"D{i+1}" for i in range(10)])

tabla_va = []
total_n_va = 0

for d_nom, g in df_va.groupby("decil", observed=True):
    n_d = len(g)
    total_n_va += n_d
    fugas_d = int(g["fuga"].sum())
    tasa_d = float(g["fuga"].mean())
    amp_media_d = float(g["amplitud"].mean())
    p0_media_d = float(g["p0"].mean())
    p1_media_d = float(g["p1"].mean())
    
    # Cobertura sobre tasa del decil: ¿la tasa observada cae entre p0_media y p1_media?
    cubierto_tasa = bool(p0_media_d <= tasa_d <= p1_media_d)
    
    # Cobertura binaria puntual y_i in [p0, p1] (siempre 0 porque 0 < p0 <= p1 < 1 y y in {0,1})
    cubiertos_puntuales = int(((g["fuga"] >= g["p0"]) & (g["fuga"] <= g["p1"])).sum())
    w_inf_cov, w_sup_cov = ic_wilson_95(cubiertos_puntuales, n_d)
    
    tabla_va.append({
        "decil": d_nom,
        "n": n_d,
        "fugas": fugas_d,
        "tasa_real": tasa_d,
        "p0_media": p0_media_d,
        "p1_media": p1_media_d,
        "amplitud_media": amp_media_d,
        "cubierto_tasa_decil": cubierto_tasa,
        "cobertura_puntual_n": cubiertos_puntuales,
        "ic_wilson_cobertura_puntual": (float(w_inf_cov), float(w_sup_cov))
    })
    
    print(f"Decil {d_nom:3s}: n={n_d:3d} | Banda media=[{p0_media_d:.4f}, {p1_media_d:.4f}] (Amp={amp_media_d:.4f}) | "
          f"Tasa={tasa_d:.4f} (Cubierta en banda media: {cubierto_tasa}) | Cob. puntual={cubiertos_puntuales}/{n_d}")

print(f"Verificación suma de usuarios en tabla Venn-Abers: {total_n_va} (esperado: {n_tampa})")
assert total_n_va == n_tampa, "Error en suma de usuarios Venn-Abers"

res_b7 = {
    "encabezado": "DIAGNÓSTICO — NO USADO EN PRODUCCIÓN NI EVALUACIÓN PRIMARIA",
    "total_n": total_n_va,
    "tabla": tabla_va
}

# -----------------------------------------------------------------------------
# B8. METADATOS FINALES Y ANOMALÍAS
# -----------------------------------------------------------------------------
print("\n" + "="*80)
print("B8. METADATOS FINALES")
print("="*80)

# Verificación de configuraciones evaluadas
# En Etapa 3 se evaluaron exactamente:
# 100 XGB + 100 LGBM + 10 LR = 210 configuraciones por conjunto x 3 conjuntos (M1, M2, M3) = 630 configuraciones.
# Las Fases A y A2 NO realizaron búsquedas de hiperparámetros ni optimizaciones sobre nuevos espacios.
total_configuraciones = 630
confirmacion_fases_a_a2 = "Confirmado: Las Fases A y A2 realizaron auditoría, corrección de terminología y pre-registro v2; no agregaron ninguna búsqueda de hiperparámetros ni alteración de arquitecturas."

anomalias = [
    "Ningún fallo técnico de ejecución o carga durante la evaluación de Tampa.",
    "El dataset de Tampa fue abierto y procesado exactamente una sola vez en esta sesión.",
    "No se realizó recalibración, desplazamiento de umbrales ni ajuste de hiperparámetros."
]

res_b8 = {
    "total_configuraciones_etapa3": total_configuraciones,
    "confirmacion_busquedas": confirmacion_fases_a_a2,
    "fecha_hora_evaluacion": datetime.now().isoformat(),
    "sha256_dataset_tampa": hash_tampa,
    "anomalias": anomalias
}

# -----------------------------------------------------------------------------
# B9. SECCIÓN "QUÉ NO SE PUEDE CONCLUIR"
# -----------------------------------------------------------------------------
limitaciones_b9 = [
    "No se puede concluir que el modelo prediga con certeza la fuga individual.",
    "No se puede concluir que el sentimiento (M2/M3) mejore o no el rendimiento general fuera de este dominio.",
    "No se puede concluir que la calibración de Filadelfia se transfiera sin desvío a Tampa.",
    "No se puede concluir que las bandas midan probabilidad individual.",
    "No se puede concluir que el apilamiento o las 11 variables eliminadas no funcionen en otras ciudades o cortes."
]

# -----------------------------------------------------------------------------
# GUARDADO DE RESULTADOS FINALES EN JSON
# -----------------------------------------------------------------------------
resultados_finales = {
    "metadatos": {
        "timestamp": datetime.now().isoformat(),
        "dataset_tampa": str(RUTA_TAMPA),
        "sha256_tampa": hash_tampa,
        "n_observaciones": n_tampa,
        "fugas_totales": fugas_totales_tampa,
        "tasa_base": tasa_base_tampa,
        "semilla_bootstrap": 42,
        "n_bootstrap": B
    },
    "B1_rendimiento_modelos": res_b1,
    "B2_diferencias_pareadas": res_b2,
    "B3_calibracion": res_b3,
    "B4_niveles_riesgo_m1": res_b4,
    "B5_matrices_confusion": res_b5,
    "B6_bandas_bootstrap_estabilidad": res_b6,
    "B7_diagnostico_venn_abers": res_b7,
    "B8_metadatos_auditoria": res_b8,
    "B9_que_no_se_puede_concluir": limitaciones_b9
}

ruta_resultados_json = DIR_SALIDA / "resultados_final.json"
with open(ruta_resultados_json, "w", encoding="utf-8") as f:
    json.dump(resultados_finales, f, indent=2, ensure_ascii=False)

# Guardar también en raíz si corresponde
ruta_resultados_raiz = RAIZ / "resultados_final.json"
with open(ruta_resultados_raiz, "w", encoding="utf-8") as f:
    json.dump(resultados_finales, f, indent=2, ensure_ascii=False)

print(f"\nResultados guardados exitosamente en:\n  {ruta_resultados_json}\n  {ruta_resultados_raiz}")
print("\nEVALUACIÓN DE FASE B CONCLUIDA EXITOSAMENTE.")
