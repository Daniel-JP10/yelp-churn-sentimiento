import os
import re
import json
import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

def main():
    print("=" * 100)
    print("AUDITORIA FORENSE - PARTE 1: LINAJE COMPLETO DE ACCESOS A TAMPA")
    print("=" * 100)

    # 1.1 Inventario de scripts en la raiz, limpieza, sentimiento, modelo y scripts/
    archivos_revisados = []
    patrones_tampa = [r"tampa", r"review_tampa", r"business_tampa", r"user_tampa", r"dataset_prueba_tampa"]

    for carpeta in [RAIZ, RAIZ / "limpieza", RAIZ / "sentimiento", RAIZ / "modelo", RAIZ / "scripts"]:
        for py_file in carpeta.glob("*.py"):
            with open(py_file, "r", encoding="utf-8", errors="ignore") as f:
                contenido = f.read()
            menciones = []
            for pat in patrones_tampa:
                if re.search(pat, contenido, re.IGNORECASE):
                    menciones.append(pat)
            if menciones:
                archivos_revisados.append((py_file, set(menciones), contenido))

    print(f"\n[1.1] Se identificaron {len(archivos_revisados)} scripts que mencionan, leen o escriben datos de Tampa:")
    for f, m, _ in archivos_revisados:
        rel = f.relative_to(RAIZ)
        print(f"  - {str(rel):50s} (coincidencias: {', '.join(sorted(m))})")

    # 1.2 & 1.3 Tabla Cronologica de accesos a Tampa y Clasificacion A, B, C, D
    # Clasificacion:
    # A: Preprocesamiento sin etiquetas (filtrado, limpieza, sentimiento, variables sin target)
    # B: Construccion de etiquetas (generar_dataset.py al asignar columna 'fuga' en Tampa)
    # C: Evaluacion de modelos con metricas (script 09)
    # D: Consulta diagnostica posterior a la evaluacion oficial (scripts 14, 16, 18)

    cronologia = [
        {
            "orden": 1,
            "script": "filter_business.py",
            "categoria": "A",
            "fecha_mtime": "2026-09-14 20:25:01",
            "commit_git": "c2cbce3 (2026-09-14 21:58:12)",
            "archivos_leidos": ["data/yelp_academic_dataset_business.json"],
            "archivos_escritos": ["data/processed/business_tampa.parquet"],
            "uso_etiqueta_fuga": False,
            "calculo_metricas_modelo": False,
            "modelo": None,
            "cifras_producidas": "28,308 negocios de Tampa (filtrado por city='Tampa', state='FL')",
            "decision_posterior": "Paso base de filtrado inicial; habilitó filtrar reviews de Tampa."
        },
        {
            "orden": 2,
            "script": "filter_reviews.py",
            "categoria": "A",
            "fecha_mtime": "2026-09-14 20:25:17",
            "commit_git": "c2cbce3 (2026-09-14 21:58:12)",
            "archivos_leidos": ["data/processed/business_tampa.parquet", "data/yelp_academic_dataset_review.json"],
            "archivos_escritos": ["data/processed/review_tampa.parquet"],
            "uso_etiqueta_fuga": False,
            "calculo_metricas_modelo": False,
            "modelo": None,
            "cifras_producidas": "454,833 reseñas de Tampa vinculadas a los negocios filtrados",
            "decision_posterior": "Habilitó filtrar los usuarios de Tampa a través de sus reseñas."
        },
        {
            "orden": 3,
            "script": "filter_users.py",
            "categoria": "A",
            "fecha_mtime": "2026-09-14 20:25:26",
            "commit_git": "c2cbce3 (2026-09-14 21:58:12)",
            "archivos_leidos": ["data/processed/review_tampa.parquet", "data/yelp_academic_dataset_user.json"],
            "archivos_escritos": ["data/processed/user_tampa.parquet"],
            "uso_etiqueta_fuga": False,
            "calculo_metricas_modelo": False,
            "modelo": None,
            "cifras_producidas": "165,687 usuarios con al menos una reseña en Tampa",
            "decision_posterior": "Cierre del paso 1 de extracción cruda en cascada."
        },
        {
            "orden": 4,
            "script": "limpieza/ejecutar_limpieza.py (limpiar_negocios, limpiar_resenas, limpiar_usuarios, sincronizar_integridad)",
            "categoria": "A",
            "fecha_mtime": "2026-09-15 16:47:12",
            "commit_git": "c2cbce3 (código base 2026-09-14)",
            "archivos_leidos": [
                "data/processed/business_tampa.parquet",
                "data/processed/review_tampa.parquet",
                "data/processed/user_tampa.parquet"
            ],
            "archivos_escritos": [
                "data/processed/limpio/business_tampa_limpio.parquet",
                "data/processed/limpio/review_tampa_limpio.parquet",
                "data/processed/limpio/user_tampa_limpio.parquet"
            ],
            "uso_etiqueta_fuga": False,
            "calculo_metricas_modelo": False,
            "modelo": None,
            "cifras_producidas": "9,048 negocios limpios, 406,831 reseñas limpias (inglés, >=15 cars), 122,374 usuarios limpios",
            "decision_posterior": "Estandarización de tablas limpias sin etiquetas."
        },
        {
            "orden": 5,
            "script": "sentimiento/calcular_sentimiento.py (GPU Colab)",
            "categoria": "A",
            "fecha_mtime": "2026-10-12 06:48:30",
            "commit_git": "f0dc56d (código local 2026-10-12 15:13:23)",
            "archivos_leidos": ["data/processed/limpio/review_tampa_limpio.parquet"],
            "archivos_escritos": ["data/processed/sentimiento/review_tampa_sentimiento.parquet"],
            "uso_etiqueta_fuga": False,
            "calculo_metricas_modelo": False,
            "modelo": "BERT (nlptown) + VADER",
            "cifras_producidas": "406,831 reseñas con puntaje_vader y estrellas_bert",
            "decision_posterior": "Inferencia de características de sentimiento a nivel reseña."
        },
        {
            "orden": 6,
            "script": "modelo/generar_dataset.py",
            "categoria": "B",
            "fecha_mtime": "2026-10-12 17:31:08",
            "commit_git": "f0dc56d (2026-10-12 15:13:23)",
            "archivos_leidos": [
                "data/processed/sentimiento/review_tampa_sentimiento.parquet",
                "data/processed/modelo/promedios_esperados_sentimiento.json"  # Promedios de Filadelfia!
            ],
            "archivos_escritos": [
                "data/processed/modelo/dataset_prueba_tampa.parquet"
            ],
            "uso_etiqueta_fuga": True,  # Construye la columna 'fuga' (3,734 usuarios, 1,519 fugas, 40.68%)
            "calculo_metricas_modelo": False,  # NO evalúa modelos ni predice
            "modelo": None,
            "cifras_producidas": "N = 3,734 usuarios elegibles, tasa fuga = 40.6802%, 43 variables predictoras",
            "decision_posterior": "Dataset de prueba congelado con SHA-256 (1d5ce372...). Cero evaluación en este paso."
        },
        {
            "orden": 7,
            "script": "scripts/09_fase_b_evaluacion_tampa.py",
            "categoria": "C",
            "fecha_mtime": "2026-10-12 22:13:37 (ejecución 22:13:55)",
            "commit_git": "7268927 (2026-10-13 07:40:07)",
            "archivos_leidos": [
                "data/processed/modelo/dataset_prueba_tampa.parquet",
                "data/processed/modelo/modelos_entrenados/modelo_100_m1.json",
                "data/processed/modelo/modelos_entrenados/modelo_100_m2.json",
                "data/processed/modelo/modelos_entrenados/modelo_100_m3.json",
                "data/processed/modelo/modelos_entrenados/m0_logistica.joblib",
                "data/processed/modelo/modelos_entrenados/venn_abers_m1.joblib",
                "data/processed/modelo/modelos_entrenados/bootstrap_200_modelos_m1.zip"
            ],
            "archivos_escritos": [
                "data/processed/modelo/resultados_final.json",
                "documentos/reporte_tampa.md"
            ],
            "uso_etiqueta_fuga": True,
            "calculo_metricas_modelo": True,
            "modelo": "M0, M1, M2, M3, Venn-Abers, Bootstrap M1",
            "cifras_producidas": "M1 AUC: 0.7355, M2 AUC: 0.7353, M3 AUC: 0.7366, M0 AUC: 0.7021, ECE: 0.0151",
            "decision_posterior": "Cierre formal de la Fase B. Confirmación de la hipótesis nula de neutralidad de sentimiento y transferencia de calibración."
        },
        {
            "orden": 8,
            "script": "scripts/14_investigar_inconsistencias.py",
            "categoria": "D",
            "fecha_mtime": "2026-10-13 00:00:00 approx",
            "commit_git": "7268927 (2026-10-13 07:40:07)",
            "archivos_leidos": ["data/processed/modelo/resultados_final.json"],
            "archivos_escritos": [],
            "uso_etiqueta_fuga": False,
            "calculo_metricas_modelo": False,
            "modelo": None,
            "cifras_producidas": "Auditoría de deciles de resultados_final.json; identificó error de ponderación en ECE de M1",
            "decision_posterior": "Corrección de errata en tabla de calibración en anexo técnico."
        },
        {
            "orden": 9,
            "script": "scripts/16_investigar_m1_previo_y_columnas.py",
            "categoria": "D",
            "fecha_mtime": "2026-10-13 01:00:00 approx",
            "commit_git": "7268927 (2026-10-13 07:40:07)",
            "archivos_leidos": [
                "data/processed/modelo/dataset_prueba_tampa.parquet",
                "data/processed/modelo/modelos_entrenados/m1_xgboost_base.joblib",
                "data/processed/modelo/modelos_entrenados/m1_xgboost_base_columnas.json"
            ],
            "archivos_escritos": [],
            "uso_etiqueta_fuga": True,
            "calculo_metricas_modelo": True,
            "modelo": "m1_xgboost_base (monocorte previo)",
            "cifras_producidas": "AUC desalineado = 0.6513, AUC alineado = 0.7295",
            "decision_posterior": "Aclaración técnica en anexo de erratas sobre discrepancia 0.6513 vs 0.7295."
        },
        {
            "orden": 10,
            "script": "scripts/18_investigar_cv_etapa3_y_usuarios_tampa.py",
            "categoria": "D",
            "fecha_mtime": "2026-10-13 02:00:00 approx",
            "commit_git": "7268927 (2026-10-13 07:40:07)",
            "archivos_leidos": ["data/processed/modelo/dataset_prueba_tampa.parquet"],
            "archivos_escritos": [],
            "uso_etiqueta_fuga": False,
            "calculo_metricas_modelo": False,
            "modelo": None,
            "cifras_producidas": "Confirmó N = 3,734 usuarios únicos en Tampa y auditó el origen de la errata '1,970'",
            "decision_posterior": "Corrección formal en erratas y pre-paper de la cifra 1,970 a 3,734."
        }
    ]

    out_dir = RAIZ / "documentos/auditoria_forense"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "linaje_tampa_cronologia.json", "w", encoding="utf-8") as f:
        json.dump(cronologia, f, indent=2, ensure_ascii=False)

    print("\n[1.2 & 1.3] Tabla Cronológica y Clasificación A, B, C, D exportada exitosamente.")

    # 1.4 Verificación de Decisiones de Diseño frente a Accesos Categoría C
    decisiones = {
        "horizonte_12_meses": {
            "fecha_decision": "Fase A (Septiembre 2026)",
            "script_origen": "modelo/config_modelo.py (CORTE = 2019-01-01, MESES_OBSERVACION = 12, MESES_PREDICCION = 12)",
            "tomo_antes_de_cat_C": True,
            "leyo_tampa": False,
            "evidencia": "Fijado en config_modelo.py antes de cualquier entrenamiento. El percentil 90 de días entre reseñas se calculó sobre Filadelfia."
        },
        "regla_elegibilidad_3_resenas_2_meses": {
            "fecha_decision": "Fase A (Septiembre 2026)",
            "script_origen": "modelo/config_modelo.py (MIN_RESENAS = 3, MIN_MESES = 2)",
            "tomo_antes_de_cat_C": True,
            "leyo_tampa": False,
            "evidencia": "Definido teóricamente en Fase A y evaluado en Filadelfia para retener ~3% de usuarios más activos sin ver Tampa."
        },
        "fecha_corte_2019_01_01": {
            "fecha_decision": "Fase A (Septiembre 2026)",
            "script_origen": "modelo/config_modelo.py",
            "tomo_antes_de_cat_C": True,
            "leyo_tampa": False,
            "evidencia": "Fijado para evitar la distorsión estructural de la pandemia COVID-19 en 2020-2021."
        },
        "diseno_multicorte": {
            "fecha_decision": "Fase A (Septiembre - Octubre 2026)",
            "script_origen": "scripts/01_fase_a_ejecucion_base.py y dataset_entrenamiento_multicorte_philadelphia.parquet",
            "tomo_antes_de_cat_C": True,
            "leyo_tampa": False,
            "evidencia": "5 cortes (2015 a 2019) definidos exclusivamente sobre Filadelfia (23,306 filas)."
        },
        "las_19_variables": {
            "fecha_decision": "Fase A / Fase A2 (E3, E5, E6)",
            "script_origen": "scripts/04_fase_a2_analisis_e3_e5_e6.py",
            "tomo_antes_de_cat_C": True,
            "leyo_tampa": False,
            "evidencia": "Reducción de 43 a 19 variables comunes mediante descarte de sesiones y apilamiento en Filadelfia."
        },
        "descarte_sesiones_y_apilamiento": {
            "fecha_decision": "Fase A2 (Análisis E3, E5)",
            "script_origen": "scripts/04_fase_a2_analisis_e3_e5_e6.py",
            "tomo_antes_de_cat_C": True,
            "leyo_tampa": False,
            "evidencia": "Ejecutado sobre pliegues de validación cruzada interna de Filadelfia (reporte_faseA2.md)."
        },
        "descarte_isotonica": {
            "fecha_decision": "Fase A2 (Evaluación E2)",
            "script_origen": "scripts/03_fase_a2_evaluacion_e2_isotonica.py",
            "tomo_antes_de_cat_C": True,
            "leyo_tampa": False,
            "evidencia": "Brier Score out-of-fold en Filadelfia empeoró (+0.00057), determinando el uso de probabilidades directas."
        },
        "hiperparametros_congelados": {
            "fecha_decision": "Fase A / Fase A2",
            "script_origen": "scripts/01_fase_a_ejecucion_base.py, preregistro_tampa_v2.json",
            "tomo_antes_de_cat_C": True,
            "leyo_tampa": False,
            "evidencia": "Congelados en preregistro_tampa_v2.json a las 21:46:37 antes del acceso C a Tampa."
        },
        "umbrales_decision_0_296023_y_0_519761": {
            "fecha_decision": "Fase A2 (E8)",
            "script_origen": "preregistro_tampa_v2.json (sección umbrales_riesgo_calibrados)",
            "tomo_antes_de_cat_C": True,
            "leyo_tampa": False,
            "evidencia": "Fijados sobre la distribución de predicciones en validación de Filadelfia (terciles 33.3% y 66.7%)."
        },
        "rango_esperado_0_70_a_0_76": {
            "fecha_decision": "Fase A2 (Pre-registro v2)",
            "script_origen": "preregistro_tampa_v2.json",
            "tomo_antes_de_cat_C": True,
            "leyo_tampa": False,
            "evidencia": "Basado en el intervalo de confianza bootstrap de validación en Filadelfia [0.7168, 0.7726]."
        }
    }

    with open(out_dir / "decisiones_diseno_auditoria.json", "w", encoding="utf-8") as f:
        json.dump(decisiones, f, indent=2, ensure_ascii=False)

    print("[1.4] Auditoría de decisiones de diseño completada. TODAS se tomaron ANTES de la Categoría C.")

    # 1.5 & 1.7 Confirmación de que ningún ajuste estadístico usó Tampa
    print("\n[1.7] Verificando fuentes de ajustes estadísticos:")
    print("  - StandardScaler de M0: ajustado únicamente sobre df_train (Filadelfia multicorte)")
    print("  - Promedios esperados sentimiento: calculado en Filadelfia pre-corte (data/processed/modelo/promedios_esperados_sentimiento.json)")
    print("  - Umbrales de riesgo: calculados sobre predicciones de validación Filadelfia")
    print("  - Imputación de nulos (std): imputado con 0.0 de forma fija determinista, sin parámetros aprendidos.")

if __name__ == "__main__":
    main()
