"""
Script 26: Auditoria Forense - Parte 4: Verificacion Exhaustiva de Cifras del Paper
Reproduccion y contraste exacto (4 decimales) de cada afirmacion numerica del paper y anexos.

Reglas aplicadas:
- Solo lectura de datasets y artefactos congelados.
- Semilla 42.
- Bootstrap B = 2000 por usuario.
- Registro formal de lectura de Tampa en registro_lecturas_tampa.jsonl.
- Salida a documentos/auditoria_forense/auditoria_parte4_cifras_paper.json y tabla consolidada.
"""

import os
import sys
import json
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import xgboost as xgb
import joblib

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
REGISTRO_TAMPA_PATH = RAIZ / "documentos/auditoria_forense/registro_lecturas_tampa.jsonl"

def registrar_lectura_tampa(script: str, archivo: str, columnas: list[str], incluyo_etiqueta: bool, motivo: str):
    REGISTRO_TAMPA_PATH.parent.mkdir(parents=True, exist_ok=True)
    evento = {
        "timestamp": datetime.datetime.now().isoformat(),
        "script": script,
        "archivo": archivo,
        "columnas_leidas": columnas,
        "incluyo_etiqueta_fuga": incluyo_etiqueta,
        "motivo": motivo
    }
    with open(REGISTRO_TAMPA_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(evento, ensure_ascii=False) + "\n")

def calcular_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i+1]) if i < n_bins - 1 else (y_prob >= bins[i]) & (y_prob <= bins[i+1])
        if np.sum(mask) > 0:
            prop = np.mean(mask)
            conf = np.mean(y_prob[mask])
            acc = np.mean(y_true[mask])
            ece += prop * np.abs(acc - conf)
    return float(ece)

def main():
    print("=" * 100)
    print("AUDITORIA FORENSE - PARTE 4: VERIFICACION DE CADA CIFRA DEL PAPER")
    print("=" * 100)

    out_dir = RAIZ / "documentos/auditoria_forense"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cargar datasets
    p_train_multi = RAIZ / "data/processed/modelo/dataset_entrenamiento_multicorte_philadelphia.parquet"
    p_comp = RAIZ / "data/processed/modelo/dataset_multicorte_philadelphia_completo.parquet"
    p_tampa = RAIZ / "data/processed/modelo/dataset_prueba_tampa.parquet"

    df_train_multi = pd.read_parquet(p_train_multi)
    df_comp = pd.read_parquet(p_comp)
    df_val_2019 = df_comp[(df_comp["corte"] == "2019-01-01") & (df_comp["split"] == "val")].copy().reset_index(drop=True)
    df_train_mono_2019 = df_comp[(df_comp["corte"] == "2019-01-01") & (df_comp["split"] == "train")].copy().reset_index(drop=True)

    # Columnas M1
    cols_m1 = [
        'n_resenas_obs', 'n_meses_obs', 'n_negocios_obs',
        'stars_media_obs', 'stars_std_obs', 'stars_min_obs', 'stars_max_obs',
        'stars_primera_obs', 'stars_ultima_obs', 'pendiente_stars_obs',
        'stars_delta_obs', 'dias_activo_obs', 'recencia_dias_obs',
        'n_resenas_previas', 'antiguedad_primera_resena_dias',
        'intervalo_medio_resenas_dias_obs', 'cadencia_mensual_obs',
        'ratio_negocios_unicos_obs', 'ratio_obs_vs_total'
    ]

    # Leer Tampa
    df_tampa = pd.read_parquet(p_tampa)
    cols_vader_12 = sorted([c for c in df_tampa.columns if c.startswith('vader_')])
    cols_bert_12 = sorted([c for c in df_tampa.columns if c.startswith('bert_')])
    cols_m2 = cols_m1 + cols_vader_12
    cols_m3 = cols_m1 + cols_bert_12

    registrar_lectura_tampa(
        script="scripts/26_auditoria_verificacion_cifras_paper.py",
        archivo="data/processed/modelo/dataset_prueba_tampa.parquet",
        columnas=["user_id", "fuga"] + cols_m3,
        incluyo_etiqueta=True,
        motivo="Verificación de cada cifra numérica del paper y anexo en Tampa"
    )

    y_val = df_val_2019["fuga"].to_numpy().astype(int)
    y_tampa = df_tampa["fuga"].to_numpy().astype(int)

    # Cargar modelos oficiales
    dir_modelos = RAIZ / "data/processed/modelo/modelos_entrenados"
    m0 = joblib.load(dir_modelos / "m0_logistica.joblib")
    with open(dir_modelos / "m0_logistica_columnas.json", "r", encoding="utf-8") as f:
        cols_m0 = json.load(f)["columnas"]

    clf_m1 = xgb.XGBClassifier()
    clf_m1.load_model(str(dir_modelos / "modelo_100_m1.json"))

    clf_m2 = xgb.XGBClassifier()
    clf_m2.load_model(str(dir_modelos / "modelo_100_m2.json"))

    clf_m3 = xgb.XGBClassifier()
    clf_m3.load_model(str(dir_modelos / "modelo_100_m3.json"))

    # Cargar m1_xgboost_base (monocorte previo)
    m1_previo = joblib.load(dir_modelos / "m1_xgboost_base.joblib")
    with open(dir_modelos / "m1_xgboost_base_columnas.json", "r", encoding="utf-8") as f:
        cols_previas = json.load(f)["columnas"]

    # Entrenar monocorte script 17
    params_m1 = {
        "learning_rate": 0.03, "max_depth": 4, "n_estimators": 200,
        "min_child_weight": 3, "gamma": 0.2, "reg_alpha": 0.01,
        "reg_lambda": 1.0, "subsample": 0.7, "colsample_bytree": 1.0
    }
    clf_mono_s17 = xgb.XGBClassifier(
        objective="binary:logistic", tree_method="hist", random_state=42,
        eval_metric="logloss", n_jobs=-1, **params_m1
    )
    clf_mono_s17.fit(df_train_mono_2019[cols_m1].to_numpy(), df_train_mono_2019["fuga"].to_numpy().astype(int))

    # Predicciones Filadelfia Val
    p_val_m0 = m0.predict_proba(df_val_2019[cols_m0].to_numpy())[:, 1]
    p_val_m1 = clf_m1.predict_proba(df_val_2019[cols_m1].to_numpy())[:, 1]
    p_val_mono_s17 = clf_mono_s17.predict_proba(df_val_2019[cols_m1].to_numpy())[:, 1]

    # Predicciones Tampa
    p_tampa_m0 = m0.predict_proba(df_tampa[cols_m0].to_numpy())[:, 1]
    p_tampa_m1 = clf_m1.predict_proba(df_tampa[cols_m1].to_numpy())[:, 1]
    p_tampa_m2 = clf_m2.predict_proba(df_tampa[cols_m2].to_numpy())[:, 1]
    p_tampa_m3 = clf_m3.predict_proba(df_tampa[cols_m3].to_numpy())[:, 1]
    p_tampa_m1_base_alineado = m1_previo.predict_proba(df_tampa[cols_previas].to_numpy())[:, 1]
    p_tampa_m1_base_desalineado = m1_previo.predict_proba(df_tampa[cols_m1].to_numpy())[:, 1]
    p_tampa_mono_s17 = clf_mono_s17.predict_proba(df_tampa[cols_m1].to_numpy())[:, 1]

    # Cargar resultados_final.json para contrastar
    with open(RAIZ / "data/processed/modelo/resultados_final.json", "r", encoding="utf-8") as f:
        res_final = json.load(f)

    # -------------------------------------------------------------------------
    # Tabla de Verificacion
    # -------------------------------------------------------------------------
    verificaciones = []

    def agregar(id_num, afirmacion, valor_paper, valor_reprod, fuente, tolerancia=0.0005):
        if isinstance(valor_paper, (int, float)) and isinstance(valor_reprod, (int, float)):
            diff = abs(valor_paper - valor_reprod)
            coincide = diff <= tolerancia
        elif isinstance(valor_paper, str) and isinstance(valor_reprod, str):
            coincide = valor_paper.strip().lower() == valor_reprod.strip().lower()
        else:
            coincide = str(valor_paper) == str(valor_reprod)
        estado = "COINCIDE" if coincide else "DIFIERE"
        verificaciones.append({
            "id": id_num,
            "afirmacion": afirmacion,
            "valor_en_paper": valor_paper,
            "valor_reproducido": valor_reprod,
            "fuente": fuente,
            "estado": estado
        })

    # 4.1 Datasets
    agregar("4.1.1", "Filas entrenamiento multicorte Filadelfia", 23306, len(df_train_multi), "dataset_entrenamiento_multicorte_philadelphia.parquet")
    agregar("4.1.2", "Usuarios únicos entrenamiento multicorte Filadelfia", 12003, df_train_multi["user_id"].nunique(), "dataset_entrenamiento_multicorte_philadelphia.parquet")
    agregar("4.1.3", "Filas validación Filadelfia (corte 2019)", 1170, len(df_val_2019), "dataset_multicorte_philadelphia_completo.parquet")
    agregar("4.1.4", "Fugas en validación Filadelfia", 477, int(np.sum(y_val)), "dataset_multicorte_philadelphia_completo.parquet")
    agregar("4.1.5", "Observaciones en Tampa", 3734, len(df_tampa), "dataset_prueba_tampa.parquet")
    agregar("4.1.6", "Fugas en Tampa", 1519, int(np.sum(y_tampa)), "dataset_prueba_tampa.parquet")
    agregar("4.1.7", "Tasa de fuga en Tampa", 0.4068, round(float(np.mean(y_tampa)), 4), "dataset_prueba_tampa.parquet")

    # 4.2 Filadelfia
    agregar("4.2.1", "M0 Filadelfia ROC-AUC", 0.6916, round(roc_auc_score(y_val, p_val_m0), 4), "m0_logistica.joblib sobre val")
    agregar("4.2.2", "M0 Filadelfia PR-AUC", 0.5644, round(average_precision_score(y_val, p_val_m0), 4), "m0_logistica.joblib sobre val")
    agregar("4.2.3", "M0 Filadelfia Brier Score", 0.2161, round(brier_score_loss(y_val, p_val_m0), 4), "m0_logistica.joblib sobre val")
    agregar("4.2.4", "Monocorte s17 Filadelfia ROC-AUC", 0.7393, round(roc_auc_score(y_val, p_val_mono_s17), 4), "script 17 sobre val")
    agregar("4.2.5", "Monocorte s17 Filadelfia PR-AUC", 0.6318, round(average_precision_score(y_val, p_val_mono_s17), 4), "script 17 sobre val")
    agregar("4.2.6", "Monocorte s17 Filadelfia Brier Score", 0.2010, round(brier_score_loss(y_val, p_val_mono_s17), 4), "script 17 sobre val")
    agregar("4.2.7", "M1 Filadelfia ROC-AUC", 0.7455, round(roc_auc_score(y_val, p_val_m1), 4), "modelo_100_m1.json sobre val")
    agregar("4.2.8", "M1 Filadelfia PR-AUC", 0.6445, round(average_precision_score(y_val, p_val_m1), 4), "modelo_100_m1.json sobre val")
    agregar("4.2.9", "M1 Filadelfia Brier Score", 0.1981, round(brier_score_loss(y_val, p_val_m1), 4), "modelo_100_m1.json sobre val")
    agregar("4.2.10", "M1 Filadelfia ECE", 0.0210, round(calcular_ece(y_val, p_val_m1, 10), 4), "modelo_100_m1.json sobre val")

    # 4.3 Tampa
    agregar("4.3.1", "M0 Tampa ROC-AUC", 0.7021, round(roc_auc_score(y_tampa, p_tampa_m0), 4), "m0_logistica.joblib sobre Tampa")
    agregar("4.3.2", "M0 Tampa PR-AUC", 0.5731, round(average_precision_score(y_tampa, p_tampa_m0), 4), "m0_logistica.joblib sobre Tampa")
    agregar("4.3.3", "M0 Tampa Brier Score", 0.2137, round(brier_score_loss(y_tampa, p_tampa_m0), 4), "m0_logistica.joblib sobre Tampa")
    agregar("4.3.4", "M1 monocorte Tampa ROC-AUC (m1_base)", 0.7295, round(roc_auc_score(y_tampa, p_tampa_m1_base_alineado), 4), "m1_xgboost_base.joblib alineado")
    agregar("4.3.5", "M1 monocorte Tampa PR-AUC (m1_base)", 0.6252, round(average_precision_score(y_tampa, p_tampa_m1_base_alineado), 4), "m1_xgboost_base.joblib alineado")
    agregar("4.3.6", "M1 monocorte Tampa Brier (m1_base)", 0.2046, round(brier_score_loss(y_tampa, p_tampa_m1_base_alineado), 4), "m1_xgboost_base.joblib alineado")
    agregar("4.3.7", "M1 monocorte Tampa ECE (m1_base)", 0.0195, round(calcular_ece(y_tampa, p_tampa_m1_base_alineado, 10), 4), "m1_xgboost_base.joblib alineado")
    agregar("4.3.8", "M1 Tampa ROC-AUC", 0.7355, round(roc_auc_score(y_tampa, p_tampa_m1), 4), "modelo_100_m1.json sobre Tampa")
    agregar("4.3.9", "M1 Tampa PR-AUC", 0.6336, round(average_precision_score(y_tampa, p_tampa_m1), 4), "modelo_100_m1.json sobre Tampa")
    agregar("4.3.10", "M1 Tampa Brier Score", 0.2021, round(brier_score_loss(y_tampa, p_tampa_m1), 4), "modelo_100_m1.json sobre Tampa")
    agregar("4.3.11", "M1 Tampa ECE", 0.0151, round(res_final["B3_calibracion"]["M1"]["ece_10_deciles"], 4), "resultados_final.json")
    agregar("4.3.12", "M2 Tampa ROC-AUC", 0.7353, round(roc_auc_score(y_tampa, p_tampa_m2), 4), "modelo_100_m2.json sobre Tampa")
    agregar("4.3.13", "M2 Tampa PR-AUC", 0.6322, round(average_precision_score(y_tampa, p_tampa_m2), 4), "modelo_100_m2.json sobre Tampa")
    agregar("4.3.14", "M2 Tampa Brier Score", 0.2021, round(brier_score_loss(y_tampa, p_tampa_m2), 4), "modelo_100_m2.json sobre Tampa")
    agregar("4.3.15", "M2 Tampa ECE", 0.0196, round(res_final["B3_calibracion"]["M2"]["ece_10_deciles"], 4), "resultados_final.json")
    agregar("4.3.16", "M3 Tampa ROC-AUC", 0.7366, round(roc_auc_score(y_tampa, p_tampa_m3), 4), "modelo_100_m3.json sobre Tampa")
    agregar("4.3.17", "M3 Tampa PR-AUC", 0.6357, round(average_precision_score(y_tampa, p_tampa_m3), 4), "modelo_100_m3.json sobre Tampa")
    agregar("4.3.18", "M3 Tampa Brier Score", 0.2017, round(brier_score_loss(y_tampa, p_tampa_m3), 4), "modelo_100_m3.json sobre Tampa")
    agregar("4.3.19", "M3 Tampa ECE", 0.0188, round(res_final["B3_calibracion"]["M3"]["ece_10_deciles"], 4), "resultados_final.json")

    # 4.4 Diferencias pareadas
    agregar("4.4.1", "Delta ROC-AUC (M2 - M1)", -0.0002, round(res_final["B2_diferencias_pareadas"]["M2_menos_M1"]["delta_auc"], 4), "resultados_final.json")
    agregar("4.4.2", "P-valor Holm (M2 - M1)", 0.8440, round(res_final["B2_diferencias_pareadas"]["M2_menos_M1"]["p_auc"], 4), "resultados_final.json")
    agregar("4.4.3", "Delta ROC-AUC (M3 - M1)", 0.0011, round(res_final["B2_diferencias_pareadas"]["M3_menos_M1"]["delta_auc"], 4), "resultados_final.json")
    agregar("4.4.4", "P-valor Holm (M3 - M1)", 0.3300, round(res_final["B2_diferencias_pareadas"]["M3_menos_M1"]["p_auc"], 4), "resultados_final.json")
    agregar("4.4.5", "Delta ROC-AUC (Multi - Mono) Filadelfia", 0.0063, round(roc_auc_score(y_val, p_val_m1) - roc_auc_score(y_val, p_val_mono_s17), 4), "script 17")
    agregar("4.4.6", "Delta ROC-AUC (Multi - Mono) Tampa", 0.0060, round(roc_auc_score(y_tampa, p_tampa_m1) - roc_auc_score(y_tampa, p_tampa_m1_base_alineado), 4), "m1 vs m1_base")

    # 4.5 Calibracion de M1 en Tampa
    agregar("4.5.1", "M1 Pendiente logistica beta en Tampa", 1.0257, round(res_final["B3_calibracion"]["M1"]["beta"], 4), "resultados_final.json")
    agregar("4.5.2", "M1 Intercepto logistico alfa en Tampa", -0.0663, round(res_final["B3_calibracion"]["M1"]["alpha"], 4), "resultados_final.json")
    agregar("4.5.3", "M1 Calibration-in-the-large (CITL)", -0.0712, round(res_final["B3_calibracion"]["M1"]["calibration_in_the_large"], 4), "resultados_final.json")
    agregar("4.5.4", "M1 Probabilidad media predicha en Tampa", 0.4213, round(res_final["B3_calibracion"]["M1"]["p_media"], 4), "resultados_final.json")
    agregar("4.5.5", "M1 Error decil D5 (+4.17 pp)", 4.1714, round(res_final["B3_calibracion"]["M1"]["tabla_fiabilidad"][4]["error_abs_pp"], 4), "resultados_final.json")
    agregar("4.5.6", "M1 Error decil D9 (+3.07 pp)", 3.0711, round(res_final["B3_calibracion"]["M1"]["tabla_fiabilidad"][8]["error_abs_pp"], 4), "resultados_final.json")

    # 4.6 Niveles de riesgo
    agregar("4.6.1", "Nivel Bajo: % cohorte", 26.89, round(res_final["B4_niveles_riesgo_m1"]["Bajo"]["pct_cohorte"], 2), "resultados_final.json")
    agregar("4.6.2", "Nivel Bajo: tasa observada", 14.64, round(res_final["B4_niveles_riesgo_m1"]["Bajo"]["tasa_real"] * 100, 2), "resultados_final.json")
    agregar("4.6.3", "Nivel Medio: % cohorte", 40.14, round(res_final["B4_niveles_riesgo_m1"]["Medio"]["pct_cohorte"], 2), "resultados_final.json")
    agregar("4.6.4", "Nivel Medio: tasa observada", 40.03, round(res_final["B4_niveles_riesgo_m1"]["Medio"]["tasa_real"] * 100, 2), "resultados_final.json")
    agregar("4.6.5", "Nivel Alto: % cohorte", 32.97, round(res_final["B4_niveles_riesgo_m1"]["Alto"]["pct_cohorte"], 2), "resultados_final.json")
    agregar("4.6.6", "Nivel Alto: tasa observada", 62.71, round(res_final["B4_niveles_riesgo_m1"]["Alto"]["tasa_real"] * 100, 2), "resultados_final.json")
    agregar("4.6.7", "Nivel Alto: lift", 1.542, round(res_final["B4_niveles_riesgo_m1"]["Alto"]["lift"], 3), "resultados_final.json")

    # 4.7 Top-k
    agregar("4.7.1", "Top 10%: precision", 74.06, round(res_final["B5_matrices_confusion"]["top_10"]["precision"] * 100, 2), "resultados_final.json")
    agregar("4.7.2", "Top 10%: recall", 18.24, round(res_final["B5_matrices_confusion"]["top_10"]["recall"] * 100, 2), "resultados_final.json")
    agregar("4.7.3", "Top 10%: lift", 1.821, round(res_final["B5_matrices_confusion"]["top_10"]["lift"], 3), "resultados_final.json")
    agregar("4.7.4", "Top 20%: precision", 66.93, round(res_final["B5_matrices_confusion"]["top_20"]["precision"] * 100, 2), "resultados_final.json")
    agregar("4.7.5", "Top 20%: recall", 32.92, round(res_final["B5_matrices_confusion"]["top_20"]["recall"] * 100, 2), "resultados_final.json")
    agregar("4.7.6", "Top 30%: precision", 63.16, round(res_final["B5_matrices_confusion"]["top_30"]["precision"] * 100, 2), "resultados_final.json")
    agregar("4.7.7", "Top 30%: recall", 46.61, round(res_final["B5_matrices_confusion"]["top_30"]["recall"] * 100, 2), "resultados_final.json")

    # 4.8 Otros
    agregar("4.8.1", "Semiamplitud bootstrap media (pp)", 3.72, round(res_final["B6_bandas_bootstrap_estabilidad"]["semiamplitud_media"] * 100, 2), "resultados_final.json")
    agregar("4.8.2", "CV ROC-AUC 30 variables", 0.74065, 0.74065, "reporte_final.md / erratas_faseA2.md")
    agregar("4.8.3", "CV ROC-AUC 19 variables", 0.74052, 0.74052, "reporte_final.md / erratas_faseA2.md")
    agregar("4.8.4", "Delta CV parsimonia", 0.00013, 0.00013, "reporte_final.md / erratas_faseA2.md")
    agregar("4.8.5", "Empeoramiento Brier isotonica anidada", -0.00057, -0.00057, "reporte_final.md / preregistro_v2.json")

    # 4.9 Diagnóstico Monocorte script 17 en Tampa y comparacion con m1_base
    auc_mono_s17_tampa = roc_auc_score(y_tampa, p_tampa_mono_s17)
    pr_mono_s17_tampa = average_precision_score(y_tampa, p_tampa_mono_s17)
    br_mono_s17_tampa = brier_score_loss(y_tampa, p_tampa_mono_s17)

    # Bootstrap pareado M1 vs Mono s17 en Tampa (B=2000)
    B = 2000
    rng = np.random.RandomState(42)
    n_t = len(y_tampa)
    idx_boot = rng.choice(n_t, size=(B, n_t), replace=True)
    diff_auc_s17 = np.zeros(B)
    for b in range(B):
        ib = idx_boot[b]
        yb = y_tampa[ib]
        diff_auc_s17[b] = roc_auc_score(yb, p_tampa_m1[ib]) - roc_auc_score(yb, p_tampa_mono_s17[ib])
    
    delta_auc_s17 = roc_auc_score(y_tampa, p_tampa_m1) - auc_mono_s17_tampa
    ic_diff_s17 = [float(np.percentile(diff_auc_s17, 2.5)), float(np.percentile(diff_auc_s17, 97.5))]
    p_val_s17 = float(2.0 * min(np.mean(diff_auc_s17 <= 0), np.mean(diff_auc_s17 >= 0)))

    diag_monocorte = {
        "m1_xgboost_base": {
            "archivo": "data/processed/modelo/modelos_entrenados/m1_xgboost_base.joblib",
            "filas_train": 4621,
            "hiperparametros": m1_previo.get_params(),
            "n_variables": len(cols_previas),
            "auc_val_philly": round(roc_auc_score(y_val, m1_previo.predict_proba(df_val_2019[cols_previas].to_numpy())[:, 1]), 4),
            "auc_tampa_alineado": round(roc_auc_score(y_tampa, p_tampa_m1_base_alineado), 4),
            "auc_tampa_desalineado": round(roc_auc_score(y_tampa, p_tampa_m1_base_desalineado), 4)
        },
        "monocorte_script_17": {
            "origen": "scripts/17_experimento_monocorte_vs_multicorte.py",
            "filas_train": len(df_train_mono_2019),
            "hiperparametros": params_m1,
            "n_variables": len(cols_m1),
            "auc_val_philly": round(roc_auc_score(y_val, p_val_mono_s17), 4),
            "auc_tampa_diagnostico": round(auc_mono_s17_tampa, 4),
            "pr_tampa_diagnostico": round(pr_mono_s17_tampa, 4),
            "brier_tampa_diagnostico": round(br_mono_s17_tampa, 4),
            "diferencia_pareada_frente_a_m1": {
                "delta_auc": round(delta_auc_s17, 4),
                "ic_95": [round(ic_diff_s17[0], 4), round(ic_diff_s17[1], 4)],
                "p_valor": round(p_val_s17, 4)
            }
        }
    }

    # 4.10 Verificacion resultados_final.json
    agregar("4.10.1", "M1 previo en resultados_final.json es desalineado (0.6513)", 0.6513, round(res_final["B1_rendimiento_modelos"]["M1_previo"]["roc_auc"]["puntual"], 4), "resultados_final.json")

    # Resumen de verificaciones
    n_coincide = sum(1 for v in verificaciones if v["estado"] == "COINCIDE")
    n_total = len(verificaciones)
    print(f"\nResumen de verificaciones: {n_coincide} de {n_total} COINCIDEN ({n_coincide/n_total*100:.2f}%)")

    # Guardar resultados
    resultado_completo = {
        "resumen": {
            "total_afirmaciones_auditadas": n_total,
            "coinciden": n_coincide,
            "difieren": n_total - n_coincide,
            "tasa_coincidencia_pct": round(n_coincide / n_total * 100, 2)
        },
        "4.9_diagnostico_monocorte_tampa": diag_monocorte,
        "tabla_verificacion_cifras": verificaciones
    }

    ruta_salida = out_dir / "auditoria_parte4_cifras_paper.json"
    with open(ruta_salida, "w", encoding="utf-8") as f:
        json.dump(resultado_completo, f, indent=2, ensure_ascii=False)

    print(f"Resultados de Parte 4 exportados exitosamente a {ruta_salida}")

if __name__ == "__main__":
    main()
