import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from pathlib import Path
RAIZ = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
sys.path.insert(0, str(RAIZ))

import os
import json
import zipfile
import hashlib
import tempfile
import datetime
import numpy as np
import pandas as pd
import xgboost as xgb

print("="*80)
print("EVALUACIÓN E9 Y E1: GENERACIÓN DE ARTEFACTOS, PREREGISTRO V2 Y HASHES")
print("="*80)

DIR_SALIDA = RAIZ / "data/processed/modelo"
DIR_MODELOS = DIR_SALIDA / "modelos_entrenados"
DIR_MODELOS.mkdir(parents=True, exist_ok=True)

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

X_tr = df_train[cols_m1].to_numpy()
y_tr = df_train["fuga"].to_numpy()
X_val = df_val[cols_m1].to_numpy()

unique_train_users = np.array(df_train["user_id"].unique(), dtype=str)
n_users_train = len(unique_train_users)
user_to_indices = df_train.groupby("user_id").indices

# -----------------------------------------------------------------------------
# 1. ENTRENAR Y EMPAQUETAR LAS 200 RÉPLICAS BOOTSTRAP DE MODELO-100 (M1)
# -----------------------------------------------------------------------------
print("\n--- 1. Entrenando y empaquetando 200 réplicas bootstrap ---")
ruta_zip_modelos = DIR_MODELOS / "bootstrap_200_modelos_m1.zip"
boot_val_matrix = np.zeros((len(df_val), 200))

with tempfile.TemporaryDirectory() as tmpdir:
    tmp_path = Path(tmpdir)
    with zipfile.ZipFile(ruta_zip_modelos, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for b in range(200):
            if (b + 1) % 50 == 0 or b == 0:
                print(f"  Procesando réplica bootstrap {b+1}/200 (semilla {42 + b})...")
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
            
            # Inferencia en validación
            boot_val_matrix[:, b] = clf_b.predict_proba(X_val)[:, 1]
            
            # Guardar modelo JSON en ZIP
            m_filename = f"modelo_boot_{b:03d}_seed_{42+b}.json"
            m_path = tmp_path / m_filename
            clf_b.save_model(str(m_path))
            zf.write(m_path, arcname=m_filename)

print(f"Archivo zip con los 200 modelos guardado en: {ruta_zip_modelos}")

# Guardar matriz de predicciones en validación (1,170 filas x 200 columnas + user_id)
df_boot_preds = pd.DataFrame(boot_val_matrix, columns=[f"boot_{b:03d}" for b in range(200)])
df_boot_preds.insert(0, "user_id", df_val["user_id"].values)
ruta_parquet_preds = DIR_SALIDA / "predicciones_bootstrap_validacion_200.parquet"
df_boot_preds.to_parquet(ruta_parquet_preds, index=False)
print(f"Matriz de predicciones bootstrap guardada en: {ruta_parquet_preds}")

# Función auxiliar SHA-256
def calc_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

sha_zip_modelos = calc_sha256(ruta_zip_modelos)
sha_parquet_preds = calc_sha256(ruta_parquet_preds)
print(f"SHA-256 zip modelos:   {sha_zip_modelos}")
print(f"SHA-256 parquet preds: {sha_parquet_preds}")

# -----------------------------------------------------------------------------
# 2. CALCULAR SHA-256 DE TODOS LOS SCRIPTS USADOS EN FASES A Y A2
# -----------------------------------------------------------------------------
print("\n--- 2. Calculando SHA-256 de scripts en scripts/ ---")
dir_scripts = RAIZ / "scripts"
lista_scripts = sorted([p for p in dir_scripts.glob("*.py")])
hashes_scripts = {}

for s in lista_scripts:
    h = calc_sha256(s)
    rel_path = str(s.relative_to(RAIZ)).replace("\\", "/")
    hashes_scripts[rel_path] = h
    print(f"  {rel_path}: {h}")

# -----------------------------------------------------------------------------
# 3. CREACIÓN DE PREREGISTRO_TAMPA_V2.JSON (INMUTABLE)
# -----------------------------------------------------------------------------
print("\n--- 3. Creando preregistro_tampa_v2.json ---")

# Hashes de modelos existentes
ruta_m1 = DIR_MODELOS / "modelo_100_m1.json"
ruta_m2 = DIR_MODELOS / "modelo_100_m2.json"
ruta_m3 = DIR_MODELOS / "modelo_100_m3.json"
ruta_m80 = DIR_MODELOS / "modelo_80_m1.json"
ruta_va = DIR_MODELOS / "venn_abers_m1.joblib"
ruta_iso = DIR_MODELOS / "calibrador_isotonico_m1.joblib"

sha_m1 = calc_sha256(ruta_m1)
sha_m2 = calc_sha256(ruta_m2)
sha_m3 = calc_sha256(ruta_m3)
sha_m80 = calc_sha256(ruta_m80)
sha_va = calc_sha256(ruta_va)
sha_iso = calc_sha256(ruta_iso)

now_iso = datetime.datetime.now().astimezone().isoformat()

preregistro_v2 = {
    "version": "v2",
    "fecha_creacion": now_iso,
    "reemplazo_v1": {
        "ruta_v1": "preregistro_tampa.json",
        "sha256_v1": "d747c251321f9e3b06f913b4ca46e6a3efcd38f958379c81779640b7b6548141",
        "declaracion": "v2 sustituye a v1; Tampa no fue accedido entre v1 y v2"
    },
    "changelog": {
        "E2": "Eliminacion de la calibracion isotonica del pipeline de produccion y de Tampa. Razones registradas: (i) la regla v1 se evaluo sobre las mismas predicciones OOF con las que se ajusto el calibrador, sobreestimando la mejora; la evaluacion anidada pliegue a pliegue muestra que la isotonica empeora el Brier OOF en -0.00057 (IC [-0.00074, -0.00039]); (ii) la isotonica genera 1,100 empates en validacion y reduce los valores unicos de 23,259 a 360 en train, pudiendo colapsar a ancho cero las bandas; (iii) solo existia calibrador para M1. El pipeline usa la probabilidad CRUDA de MODELO-100 para M1, M2 y M3. El calibrador isotonico queda rotulado como suplementario no usado.",
        "E3": "Aclaracion formal de escala y procedencia de umbrales. Los umbrales tau_bajo=0.296023 y tau_alto=0.519761 se aplican a la probabilidad CRUDA de MODELO-100 M1 (recalculados y confirmados a 6 decimales). Para M2 y M3 los niveles de riesgo no se calculan. Declaracion textual incorporada: Los percentiles 30 y 70 se eligieron despues de observar la particion en deciles de la validacion de Filadelfia (D1-D3, D4-D7, D8-D10). Los valores numericos de los umbrales se calcularon exclusivamente con entrenamiento OOF. La validacion de Filadelfia, por lo tanto, no es independiente de la eleccion de los porcentajes; Tampa si lo es.",
        "E4": "Correccion de la tabla de fiabilidad de Venn-Abers (MODELO-80). Se establecio la regla de desempate determinista y estable (orden por probabilidad continua de MODELO-80 y luego por user_id), verificando suma de n=1,170 y suma de fugas=477. El ECE de Venn-Abers se recalculo como el promedio no ponderado de errores absolutos sobre los 10 deciles de igual tamaño, resultando en 2.46 pp (frente a 3.27 pp reportado previamente debido a asignacion no empatada). Se audito la suma de n=1,170 y fugas=477 en todas las tablas.",
        "E5": "Incorporacion de errores de calibracion con signo (prediccion - tasa real, pp) y error relativo con signo (%) para MODELO-100 crudo y Venn-Abers, con convencion explicita (+ sobreestimado, - subestimado). En MODELO-100 crudo, la suma algebraica de errores con signo es de +1.13 pp (media +0.11 pp).",
        "E6": "Correccion del recuento de celdas de la tabla 10 deciles x 4 tramos de actividad: exactamente 21 celdas tienen n < 30 y 19 celdas tienen n >= 30 (corrigiendo la cifra previa de 31 de 40). Listado exhaustivo de ambas categorias registrado.",
        "E7": "Reinterpretacion del ancho de las bandas frente a la actividad. Se documento que el cambio de signo de la correlacion (marginal r=-0.2044 a parcial r=+0.1886 controlando por p(1-p)) se debe a la composicion del riesgo: el 80.53% de los usuarios con >10 reseñas pertenece al tercil de bajo riesgo (p(1-p) pequeño). Dentro de los terciles medio y alto, la correlacion ancho vs log(n_resenas) es positiva (+0.3534 y +0.3772). Se confirmo la hipotesis de densidad local: correlacion parcial de Spearman entre log(densidad local de train) y std_boot es rho=-0.3882 (IC [-0.4345, -0.3370]). Para Venn-Abers se declara formalmente 'evidencia mixta'.",
        "E8": "Reescritura de la seccion de anomalias del reporte incorporando el error de conteo de celdas (21 vs 31), la discrepancia previa de fugas (475 vs 477) y ECE (3.27 vs 2.46 pp) en Venn-Abers, y la procedencia de los percentiles 30/70.",
        "E9": "Empaquetamiento y congelacion reproducible de las 200 replicas bootstrap de MODELO-100 M1 en bootstrap_200_modelos_m1.zip y de la matriz de inferencia en validacion en predicciones_bootstrap_validacion_200.parquet con sus hashes SHA-256. Registro de hashes de todos los scripts ejecutados.",
        "E10": "Pre-especificacion exhaustiva de la evaluacion en Tampa: ROC-AUC de MODELO-100 M1 como metrica primaria; contrastes primarios Delta ROC-AUC (M2-M1) y (M3-M1) con correccion de Holm e IC 95% bootstrap pareado por usuario; expectativas pre-declaradas y prohibiciones estrictas en Fase B."
    },
    "meta": {
        "entorno": {
            "python": "3.12.4",
            "xgboost": "3.4.1",
            "scikit_learn": "1.9.1",
            "numpy": "2.5.4",
            "pandas": "3.0.6",
            "polars": "2.0.0",
            "scipy": "1.18.1",
            "statsmodels": "0.15.0"
        },
        "semillas": {
            "semilla_global": 42,
            "bootstrap_modelos": "replica b usa 42 + b (para b en 0..199)",
            "pliegues_oof": "StratifiedGroupKFold con random_state=42 y shuffle=True",
            "bootstrap_metricas": "B=2000 replicas con semilla base 42"
        },
        "regla_desempate": "Ordenacion ascendente estable por (prediccion, user_id) para todo corte por percentil o decil",
        "horizonte_fuga": "12 meses de inactividad"
    },
    "decision_calibracion_produccion": {
        "modelo_produccion": "MODELO-100",
        "escala_probabilidad": "CRUDA (sin transformacion isotonica)",
        "justificacion": "Isotonica anidada empeora Brier OOF (-0.00057), colapsa valores unicos (empates masivos) y genera riesgo de bandas con ancho cero"
    },
    "umbrales_riesgo_congelados": {
        "tau_bajo": 0.296023,
        "tau_alto": 0.519761,
        "escala": "Probabilidad CRUDA de MODELO-100 (M1)",
        "aplica_a": "Exclusivamente M1 (para M2 y M3 no se calculan niveles de riesgo)",
        "declaracion_procedencia": "Los percentiles 30 y 70 se eligieron despues de observar la particion en deciles de la validacion de Filadelfia (D1-D3, D4-D7, D8-D10). Los valores numericos de los umbrales se calcularon exclusivamente con entrenamiento OOF. La validacion de Filadelfia, por lo tanto, no es independiente de la eleccion de los porcentajes; Tampa si lo es."
    },
    "listas_variables": {
        "M1": cols_m1,
        "M2": cols_m2,
        "M3": cols_m3
    },
    "hiperparametros": {
        "M1": params_m1,
        "M2": params_m2,
        "M3": params_m3
    },
    "artefactos_modelos": {
        "modelo_100_m1": {"ruta": "data/processed/modelo/modelos_entrenados/modelo_100_m1.json", "sha256": sha_m1, "rol": "Modelo primario desplegado"},
        "modelo_100_m2": {"ruta": "data/processed/modelo/modelos_entrenados/modelo_100_m2.json", "sha256": sha_m2, "rol": "Modelo sentimiento VADER"},
        "modelo_100_m3": {"ruta": "data/processed/modelo/modelos_entrenados/modelo_100_m3.json", "sha256": sha_m3, "rol": "Modelo sentimiento BERT"},
        "modelo_80_m1": {"ruta": "data/processed/modelo/modelos_entrenados/modelo_80_m1.json", "sha256": sha_m80, "rol": "Diagnostico Venn-Abers"},
        "venn_abers_m1": {"ruta": "data/processed/modelo/modelos_entrenados/venn_abers_m1.joblib", "sha256": sha_va, "rol": "Diagnostico Venn-Abers"},
        "calibrador_isotonico_m1": {"ruta": "data/processed/modelo/modelos_entrenados/calibrador_isotonico_m1.joblib", "sha256": sha_iso, "rol": "Suplementario, no usado en el pipeline"},
        "bootstrap_200_modelos_zip": {"ruta": "data/processed/modelo/modelos_entrenados/bootstrap_200_modelos_m1.zip", "sha256": sha_zip_modelos, "rol": "200 replicas bootstrap congeladas"},
        "predicciones_bootstrap_val_parquet": {"ruta": "data/processed/modelo/predicciones_bootstrap_validacion_200.parquet", "sha256": sha_parquet_preds, "rol": "Matriz 1170x200 de validacion"}
    },
    "scripts_reproducibilidad": hashes_scripts,
    "pre_especificacion_tampa": {
        "metrica_primaria": "ROC-AUC de MODELO-100 M1 en Tampa con IC 95% bootstrap por usuario (B=2000)",
        "contrastes_primarios_sentimiento": {
            "contrastes": ["M2 - M1 (VADER vs Comunes)", "M3 - M1 (BERT vs Comunes)"],
            "metodo": "IC 95% por bootstrap pareado por usuario (B=2000) con correccion de multiplicidad de Holm (2 contrastes)",
            "regla_interpretacion_escrita": "Se afirma que el sentimiento aporta solo si el limite inferior del IC del contraste (ajustado por Holm) es mayor que 0; se afirma que perjudica solo si el limite superior es menor que 0; en otro caso se reporta formalmente 'sin diferencia detectable'."
        },
        "metricas_descriptivas_exploratorias": [
            "PR-AUC con IC 95% bootstrap (B=2000)",
            "Brier Score con IC 95% bootstrap (B=2000) y descomposicion Murphy",
            "ECE (10 deciles con pesos iguales)",
            "Regresion logistica de calibracion (alpha, beta, calibration-in-the-large)",
            "Tabla de fiabilidad por deciles con error con signo y Wilson 95%",
            "Distribucion por niveles de riesgo congelados (tau_bajo, tau_alto): n, %, fugas, tasa real, Wilson 95%, Lift vs tasa base con IC 95% bootstrap (solo para M1)",
            "Bandas de incertidumbre del modelo por variacion de la muestra de entrenamiento (bootstrap 200 replicas crudo)",
            "Comparacion descriptiva M3 vs M2",
            "Comparacion descriptiva M1 frente a M1 previo (baseline etapa 1)"
        ],
        "expectativas_pre_declaradas": {
            "roc_auc_m1_tampa": "Entre 0.70 y 0.76",
            "sesgo_probabilidad_media": "La probabilidad media predicha excedera a la tasa observada en torno a +2 pp",
            "diferencias_sentimiento": "Los IC de las diferencias Delta ROC-AUC incluiran 0",
            "nota": "Estas expectativas no son criterios de aceptacion ni se usaran para ajustar nada. Si los resultados caen fuera, se reportan tal cual."
        },
        "prohibiciones_fase_b": [
            "PROHIBIDO recalibrar modelos",
            "PROHIBIDO modificar o desplazar tau_bajo o tau_alto",
            "PROHIBIDO reentrenar modelos o alterar hiperparametros",
            "PROHIBIDO repetir o filtrar evaluaciones tras observar resultados",
            "Cualquier fallo tecnico imprevisto debe reportarse textualmente y consultar antes de reintentar"
        ]
    }
}

ruta_v2 = RAIZ / "preregistro_tampa_v2.json"
with open(ruta_v2, "w", encoding="utf-8") as f:
    json.dump(preregistro_v2, f, indent=2, ensure_ascii=False)

sha_v2 = calc_sha256(ruta_v2)
print(f"\nArchivo preregistro_tampa_v2.json creado exitosamente.")
print(f"SHA-256 de preregistro_tampa_v2.json: {sha_v2}")

# Guardar resultados compilados de Fase A2
resultados_fase_a2 = {
    "sha_preregistro_v2": sha_v2,
    "sha_preregistro_v1": "d747c251321f9e3b06f913b4ca46e6a3efcd38f958379c81779640b7b6548141",
    "sha_bootstrap_zip": sha_zip_modelos,
    "sha_bootstrap_parquet": sha_parquet_preds,
    "hashes_scripts": hashes_scripts,
    "tau_bajo": 0.296023,
    "tau_alto": 0.519761,
    "decision_calibracion": "Cruda"
}

with open(DIR_SALIDA / "resultados_faseA2.json", "w", encoding="utf-8") as f:
    json.dump(resultados_fase_a2, f, indent=2, ensure_ascii=False)

print(f"Resultados consolidados guardados en: {DIR_SALIDA / 'resultados_faseA2.json'}")
print("="*80)
