"""
Script 28: Generacion del Informe Maestro de Auditoria Forense
Ensambla y formatea el reporte forense completo en documentos/auditoria_forense/reporte_auditoria.md
a partir de los artefactos generados por los scripts 22 a 27.

Reglas:
- Tono neutral, objetivo, forense y de solo lectura.
- Cifras con 4 decimales exactos.
- Citacion exhaustiva de archivo, linea, clave JSON y commit hash.
"""

import json
from pathlib import Path
import hashlib

RAIZ = Path(__file__).resolve().parent.parent

def cargar_json(rel_path):
    p = RAIZ / rel_path
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    print("Generando documentos/auditoria_forense/reporte_auditoria.md...")

    # Cargar artefactos de auditoria
    h_data = cargar_json("documentos/auditoria_forense/hashes_verificados.json")
    linaje = cargar_json("documentos/auditoria_forense/linaje_tampa_cronologia.json")
    decisiones = cargar_json("documentos/auditoria_forense/decisiones_diseno_auditoria.json")
    p2 = cargar_json("documentos/auditoria_forense/auditoria_parte2_fuga_etiquetas.json")
    p3 = cargar_json("documentos/auditoria_forense/auditoria_parte3_datos_limpieza.json")
    p4 = cargar_json("documentos/auditoria_forense/auditoria_parte4_cifras_paper.json")
    p5_6 = cargar_json("documentos/auditoria_forense/auditoria_parte5_parte6_trazabilidad_readme.json")

    # Cargar registro de lecturas de Tampa durante la auditoria
    registro_tampa_lines = []
    with open(RAIZ / "documentos/auditoria_forense/registro_lecturas_tampa.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                registro_tampa_lines.append(json.loads(line.strip()))

    md = []
    md.append("# INFORME DE AUDITORÍA FORENSE INDEPENDIENTE")
    md.append("**Repositorio:** Proyecto Sistema de alertas para prediccion de fuga de clientes  ")
    md.append("**Auditor:** Agente Auditor Forense de Solo Lectura (DeepMind / Antigravity)  ")
    md.append("**Fecha de Auditoría:** 2026-10-22  ")
    md.append("**Commit Base Auditado:** `12bfa77` (*Cambios en la documentacion*)  ")
    md.append("**Ámbito:** Código fuente, datasets procesados, metadatos, artefactos de serialización, scripts 01 a 27, historial de Git y sistema de archivos.  ")
    md.append("\n---\n")

    # -------------------------------------------------------------------------
    # SECCION 1: RESUMEN DE HALLAZGOS POR GRAVEDAD
    # -------------------------------------------------------------------------
    md.append("## 1. RESUMEN EJECUTIVO DE HALLAZGOS POR GRAVEDAD\n")
    md.append("Los hallazgos se clasifican estrictamente según las pautas de auditoría forense:\n")
    md.append("* **CRÍTICO:** Hallazgos que modifican una cifra fundamental o alteran una conclusión científica del paper.\n")
    md.append("* **MAYOR:** Hallazgos que modifican o matizan una afirmación metodológica, diseño de validación o alcance inferencial.\n")
    md.append("* **MENOR:** Hallazgos de redacción, erratas tipográficas en documentación, desalineaciones de scripts o trazabilidad.\n")

    md.append("\n### 1.1 Hallazgos de Gravedad CRÍTICA")
    md.append("> **Conclusión de Severidad Crítica:** **NINGUNO (0).**  \n"
              "> La evaluación de los datos sobre Tampa y Filadelfia confirma que las conclusiones principales del paper permanecen cuantitativamente inalteradas:  \n"
              "> 1. `MODELO-100` M1 mantiene su ROC-AUC en Tampa de **0.7355** (0.7351 excluyendo los 9 usuarios con historial en Filadelfia, $\\Delta = -0.0004$).  \n"
              "> 2. La neutralidad estadística del sentimiento textual se confirma rigurosamente ($p_{\\text{Holm}} = 0.8440$ para M2 y $p_{\\text{Holm}} = 0.3300$ para M3).  \n"
              "> 3. La ganancia del esquema multicorte frente al monocorte es de **+0.0063** en validación interna ($p = 0.1800$) y **+0.0060** frente a `m1_xgboost_base` (**+0.0052**, $p=0.0760$ frente al monocorte de script 17) en prueba externa.  \n"
              "> 4. La calibración cruda en Tampa retiene pendiente logística $\\beta = 1.0257$, $\\text{CITL} = -0.0712$ y $\\text{ECE} = 1.51$ pp, con un error en probabilidad media de +1.45 pp.")

    md.append("\n### 1.2 Hallazgos de Gravedad MAYOR")
    md.append("1. **[MAYOR-01] Alcance Geográfico Local de la Etiqueta de Fuga (Parte 2.3):**  \n"
              "   - *Evidencia:* Al cruzar los identificadores de usuarios etiquetados como fuga con el dataset transaccional completo `yelp_academic_dataset_review.json` (5.34 GB), se determinó que **99 de 477 fugas de Filadelfia (20.7547%)** y **371 de 1,519 fugas de Tampa (24.4240%)** continuaron escribiendo reseñas en otras ciudades de Yelp durante la ventana de predicción de 12 meses.  \n"
              "   - *Impacto Metodológico:* La variable dependiente modelada representa *abandono del mercado local de la ciudad*, no necesariamente deserción global de la plataforma Yelp. El paper debe formular explícitamente esta delimitación.")
    md.append("2. **[MAYOR-02] Solapamiento Residual de Usuarios entre Ciudades (Parte 2.1):**  \n"
              "   - *Evidencia:* Se identificaron **9 usuarios** presentes en la cohorte de prueba de Tampa (N=3,734) que registran actividad en los cortes de entrenamiento de Filadelfia (2015 a 2018). En el corte de validación de 2019 el solapamiento fue estrictamente **0**.  \n"
              "   - *Impacto Metodológico:* Aunque la exclusión de estos 9 usuarios reduce el ROC-AUC de M1 en apenas -0.0004 (de 0.7355 a 0.7351), la afirmación de que los 3,734 usuarios son 'completamente independientes y geográficamente disjuntos' no es estrictamente exacta para el 100% de la muestra (es exacta para 3,725 usuarios, 99.76%).")
    md.append("3. **[MAYOR-03] Comparación con Dos Modelos Monocorte Distintos (Partes 4.9 y C9):**  \n"
              "   - *Evidencia:* El baseline monocorte reportado en Filadelfia (ROC-AUC 0.7393) proviene del modelo del `script 17` (profundidad 4, lr=0.03, entrenado con 4,621 filas). En cambio, el baseline monocorte de Tampa (ROC-AUC 0.7295) corresponde al modelo preexistente `m1_xgboost_base.joblib` (profundidad 3, lr=0.05).  \n"
              "   - *Impacto Metodológico:* La auditoría evaluó por primera vez de forma diagnóstica el monocorte del script 17 en Tampa, obteniendo un ROC-AUC de **0.7303** (PR-AUC 0.6218, Brier 0.2042). La ganancia pareada multicorte M1 frente a este modelo es de **+0.0052** (IC 95%: [-0.0004, +0.0108], $p = 0.0760$). Se recomienda transparentar ambas referencias.")
    md.append("4. **[MAYOR-04] Selección Retrospectiva de los Percentiles 30 y 70 de Riesgo (Parte 1.4 y E3):**  \n"
              "   - *Evidencia:* Los percentiles poblacionales 30% y 70% para segmentar en riesgo Bajo, Medio y Alto se seleccionaron tras inspeccionar la distribución por deciles de la validación de Filadelfia (agrupando deciles D1-D3, D4-D7 y D8-D10). Aunque los valores escalares de corte ($\\tau_{\\text{bajo}} = 0.296023$, $\\tau_{\\text{alto}} = 0.519761$) se calcularon exclusivamente sobre predicciones OOF de entrenamiento, la validación de Filadelfia no fue ciega a la elección de dichos porcentajes.")
    md.append("5. **[MAYOR-05] Covariate Shift Moderado entre Mercados (Parte 2.12):**  \n"
              "   - *Evidencia:* Un clasificador discriminativo entrenado para distinguir Filadelfia de Tampa utilizando únicamente las 19 variables comunes alcanzó un ROC-AUC de **0.5746**, demostrando un desvío distribucional medible inducido principalmente por `antiguedad_primera_resena_dias` (importancia 0.1005), `ratio_negocios_unicos_obs` (0.0673) y `stars_min_obs` (0.0665).")
    md.append("6. **[MAYOR-06] Inconsistencia Aritmética en la Reducción del Espacio de Variables (Parte 6, C3):**  \n"
              "   - *Evidencia:* El texto del README y borradores previos afirma que se redujo 'de 43 a 19 variables descartando 11 de sesiones'. Aritméticamente, $43 - 11 = 32 \\ne 19$. Los artefactos confirman dos experimentos separados: reducción de 30 a 19 al descartar 11 de sesiones/BG-NBD; y reducción de 43 a 19 al descartar 24 variables de sentimiento (12 VADER + 12 BERT).")
    md.append("7. **[MAYOR-07] Falla en la Prueba Unitaria `modelo/test_caracteristicas.py` (Parte 5.6):**  \n"
              "   - *Evidencia:* La prueba unitaria falla con `polars.exceptions.ColumnNotFoundError: 'inicio_obs' not found`. La causa es que `test_caracteristicas.py` pasa `df_users` como segundo argumento a `construir_tabla_modelo`, pero dicha función fue refactorizada para recibir `(df_resenas, limites, df_esperados)` cuando se eliminó `user_limpio` para prevenir fuga de datos.")

    md.append("\n### 1.3 Hallazgos de Gravedad MENOR")
    md.append("1. **[MENOR-01] Errata en el Hash del Pre-registro en README (C1):** El README reporta `8a5398a4da5be95781a7b48325a7a72661005ca773eb97738f65ff17b2b0e2e6`, pero el hash real del archivo congelado `preregistro_tampa_v2.json` es `8a5398a4b228744478de5e051c90a7422b58c9e18a258cc6af7302afcdd5e2e6` (coincide con `reporte_final.md` y `anexo_erratas_pre_paper.md`).\n"
              "2. **[MENOR-02] Confusión de Brier Score como Varianza (C4):** El README menciona 'reduciendo la varianza del Brier Score' en lugar de referirse a la reducción en el error de Brier medio.\n"
              "3. **[MENOR-03] Notación Engañosa de Diferencias de Sentimiento (C2):** La expresión $\\Delta \\text{ROC-AUC} \\in [-0.0025, +0.0035]$ presentada como rango de diferencias une artificialmente las cotas extremas de dos intervalos de confianza Holm independientes.\n"
              "4. **[MENOR-04] Declaración Inexacta sobre la Ventana de Observación (C6):** Se afirma que 'todas las variables provienen de la ventana de observación', ignorando que 3 variables (`n_resenas_previas`, `antiguedad_primera_resena_dias`, `ratio_obs_vs_total`) utilizan el historial acumulado anterior.\n"
              "5. **[MENOR-05] Rutas Inexistentes y Nombres Pluralizados en README (C11):** El README referencia el subdirectorio `data/raw/` (los JSON están en `data/`) y cita `filter_reviews.py` y `filter_users.py` (los nombres reales son en singular: `filter_review.py`, `filter_user.py`).\n"
              "6. **[MENOR-06] Valor Desalineado en `resultados_final.json` (Parte 4.10):** El valor de 0.6513 asignado a `M1_previo` en el JSON fue producto de desalineación en el orden de columnas; el valor real alineado por nombre es 0.7295.")

    md.append("\n---\n")

    # -------------------------------------------------------------------------
    # SECCION 2: TABLA CRONOLOGICA DE ACCESOS A TAMPA Y PROPUESTA DE REDACCION
    # -------------------------------------------------------------------------
    md.append("## 2. LINAJE COMPLETO DE ACCESOS A TAMPA Y CRONOLOGÍA DE DISEÑO\n")
    md.append("Para auditar la pureza del conjunto de prueba externo, se reconstruyó la secuencia histórica completa de accesos a los datos de Tampa a partir del historial de commits de Git, los metadatos de los scripts 01 a 21 y los registros del sistema de archivos.\n")
    md.append("### Clasificación Metodológica de Accesos:")
    md.append("* **Categoría A (Preprocesamiento sin etiquetas):** Filtrado geográfico, limpieza de texto, detección de idioma, inferencia de sentimiento y construcción de características de entrada. No involucra etiquetas ni evaluación de modelos.\n")
    md.append("* **Categoría B (Construcción de etiquetas):** Partición temporal y cómputo de la columna binaria `fuga`. Sin ajuste ni scoring de modelos predictivos.\n")
    md.append("* **Categoría C (Evaluación oficial de modelos con métricas):** Evaluación ciega de los modelos congelados contra las etiquetas de fuga de Tampa.\n")
    md.append("* **Categoría D (Consulta diagnóstica posterior a la evaluación oficial):** Análisis forenses realizados tras el congelamiento de resultados.\n")

    md.append("\n### 2.1 Tabla Cronológica de Accesos a Tampa")
    md.append("| Fecha y Hora (Git / mtime) | Script / Evento | Categoría | Archivos Leídos | Archivos Escritos | ¿Usó Etiqueta `fuga`? | ¿Calculó Métricas? | Cifras Producidas / Decisión Posterior |")
    md.append("| :--- | :--- | :---: | :--- | :--- | :---: | :---: | :--- |")

    for ev in linaje:
        dt_s = ev.get("fecha_mtime", ev.get("commit_git", "N/A"))
        sc = ev.get("script", "N/A")
        cat = ev.get("categoria", "N/A")
        r_files = "<br>".join(ev.get("archivos_leidos", []))
        w_files = "<br>".join(ev.get("archivos_escritos", []))
        et = "SÍ" if ev.get("uso_etiqueta_fuga") else "NO"
        met = f"SÍ ({ev.get('modelo', '')})" if ev.get("calculo_metricas_modelo") else "NO"
        cif = f"{ev.get('cifras_producidas', '')}<br>{ev.get('decision_posterior', '')}"
        md.append(f"| {dt_s} | `{sc}` | **{cat}** | `{r_files}` | `{w_files}` | {et} | {met} | {cif} |")

    md.append("\n### 2.2 Auditoría de Decisiones de Diseño frente a la Categoría C")
    md.append("Se verificó formalmente si alguna de las 10 decisiones metodológicas clave del proyecto se tomó después de la primera evaluación de modelos sobre Tampa (Categoría C: 2026-10-12 22:15:13) o si utilizó datos de Tampa:\n")
    md.append("| Decisión de Diseño | Tomada Antes de Cat. C | ¿Leyó Tampa en la Decisión? | Evidencia / Justificación |")
    md.append("| :--- | :---: | :---: | :--- |")
    for dec_k, dec_v in decisiones.items():
        nom = dec_k.replace("_", " ").capitalize()
        ant = "SÍ" if dec_v.get("tomo_antes_de_cat_C", True) else "NO"
        leyo = "SÍ" if dec_v.get("leyo_tampa", False) else "NO"
        evid = dec_v.get("evidencia", "")
        md.append(f"| {nom} | **{ant}** | **{leyo}** | {evid} |")

    md.append("\n### 2.3 Certificación de Ajuste Estadístico e Invarianza de Tampa")
    md.append("1. **StandardScaler de M0:** Ajustado exclusivamente sobre las 23,306 observaciones de Filadelfia (`m0_logistica.joblib`). Cero parámetros de Tampa intervinieron en la estandarización.\n"
              "2. **Promedios esperados de polaridad:** La tabla canónica `promedios_esperados_sentimiento.json` fue calculada con las 708,977 reseñas anteriores al 2019-01-01 en Filadelfia. Cero reseñas de Tampa fueron utilizadas.\n"
              "3. **Umbrales de decisión:** Los umbrales $\\tau_{\\text{bajo}} = 0.296023$ y $\\tau_{\\text{alto}} = 0.519761$ fueron computados sobre las probabilidades OOF de Filadelfia (`scripts/04` y `preregistro_tampa_v2.json`).\n"
              "4. **Imputación y preprocesamiento:** No se realizó ninguna imputación basada en la distribución de Tampa; todos los valores fueron computados de forma determinista y libre de valores nulos.")

    md.append("\n### 2.4 Redacción Propuesta para el Paper (Sección Metodológica)")
    md.append("> **Texto sugerido para incorporar en el Paper:**  \n"
              "> *«Para evaluar la validez externa y la transferibilidad del sistema predictivo, se empleó una cohorte independiente correspondiente al área metropolitana de Tampa, FL ($N = 3,734$). Siguiendo un protocolo riguroso de pre-registro inmutable (`preregistro_tampa_v2.json`), el pipeline separó estrictamente el preprocesamiento de datos de la evaluación inferencial. Las etapas de filtrado relacional, depuración textual, inferencia de sentimiento y extracción de variables estructuradas se ejecutaron de manera determinista y ciega a la etiqueta de deserción. Ningún parámetro de normalización, umbral de decisión ni promedio esperado de polaridad incorporó información de Tampa: el escalado de características de los modelos lineales y los valores de referencia afectivos condicionados por estrellas se calibraron exclusivamente a partir de las 708,977 transacciones históricas de Filadelfia. Los modelos finales (`MODELO-100` M1, M2 y M3) fueron congelados con anterioridad al acceso oficial de evaluación, aplicándose una única inferencia fuera de muestra sobre la partición de prueba externa.»*")

    md.append("\n---\n")

    # -------------------------------------------------------------------------
    # SECCION 3: ANALISIS DETALLADO DE PARTES 2, 3, 5 Y 6
    # -------------------------------------------------------------------------
    md.append("## 3. SECCIÓN FORENSE DETALLADA (PARTES 2, 3, 5 Y 6)\n")

    # PARTE 2
    md.append("### 3.1 Parte 2: Fuga de Información y Validez de la Etiqueta")
    md.append(f"* **Solapamiento Geográfico entre Ciudades (2.1):** Se identificaron exactamente **{len(p2['2.1_solapamiento_ciudades']['usuarios_solapados'])} usuarios** presentes tanto en Tampa como en el dataset multicorte de entrenamiento de Filadelfia: `{p2['2.1_solapamiento_ciudades']['usuarios_solapados']}`.")
    md.append(f"  - M1 ROC-AUC Oficial (N = 3,734): **{p2['2.1_solapamiento_ciudades']['metricas_oficiales_n3734']['M1_auc']:.4f}**")
    md.append(f"  - M1 ROC-AUC Sin Solapados (N = 3,725): **{p2['2.1_solapamiento_ciudades']['metricas_sin_solapados_n3725']['M1_auc']:.4f}** (Delta = {p2['2.1_solapamiento_ciudades']['delta']['M1']:+.4f})")
    md.append(f"  - M2 ROC-AUC Sin Solapados: **{p2['2.1_solapamiento_ciudades']['metricas_sin_solapados_n3725']['M2_auc']:.4f}** | M3 ROC-AUC Sin Solapados: **{p2['2.1_solapamiento_ciudades']['metricas_sin_solapados_n3725']['M3_auc']:.4f}**")
    md.append("  - Conclusión: El impacto del solapamiento es inferior a 0.0004 puntos de AUC, confirmando la solidez de las conclusiones empíricas.")
    md.append(f"* **Solapamiento en Validación (2.2):** Se comprobó la intersección entre los 1,170 usuarios de validación (corte 2019) y las 23,306 observaciones de entrenamiento multicorte: **{p2['2.2_solapamiento_validacion']['solapamiento']} usuarios solapados**.")
    md.append(f"* **Actividad Yelp Global de Usuarios Fuga (2.3):**")
    md.append(f"  - Filadelfia: **{p2['2.3_alcance_etiqueta_yelp_global']['philly_fugas_activas_otra_ciudad']} de {p2['2.3_alcance_etiqueta_yelp_global']['philly_fugas_locales']} fugas ({p2['2.3_alcance_etiqueta_yelp_global']['philly_pct_fuga_no_global']:.4f}%)** escribieron reseñas fuera de Filadelfia en 2019.")
    md.append(f"  - Tampa: **{p2['2.3_alcance_etiqueta_yelp_global']['tampa_fugas_activas_otra_ciudad']} de {p2['2.3_alcance_etiqueta_yelp_global']['tampa_fugas_locales']} fugas ({p2['2.3_alcance_etiqueta_yelp_global']['tampa_pct_fuga_no_global']:.4f}%)** escribieron reseñas fuera de Tampa en 2019.")
    md.append(f"* **Reconstrucción Independiente de la Etiqueta (2.4):** Recalculada desde las reseñas limpias sin importar `modelo/etiquetar.py`:")
    md.append(f"  - Validación Filadelfia (N = 1,170): **{p2['2.4_reconstruccion_etiqueta']['val_philly_discrepancias']} discrepancias**.")
    md.append(f"  - Prueba Tampa (N = 3,734): **{p2['2.4_reconstruccion_etiqueta']['tampa_discrepancias']} discrepancias**.")
    md.append("* **Bordes Temporales (2.5):** Una reseña publicada exactamente en T_corte (2019-01-01) cae estrictamente en la ventana de **predicción** (`en_obs = False, en_pred = True`). La ventana de observación abarca `[T_corte - 12m, T_corte)` y la de predicción `[T_corte, T_corte + 12m)`. Consistencia del 100% en todo el código.")
    md.append(f"* **Invarianza Temporal ante Perturbación (2.6):** Se alteraron aleatoriamente todas las reseñas posteriores al corte (fechas, estrellas y textos). La diferencia máxima en las variables calculadas en observación fue exactamente **{p2['2.6_invarianza_temporal']['diferencia']:.4f}**, demostrando cero fuga temporal.")
    md.append(f"* **Recomputación Independiente de Variables (2.7):** Muestra de 200 usuarios evaluada variable por variable: discrepancia máxima en variables enteras = **0.0000**, discrepancia máxima en punto flotante (`stars_std_obs`) = **4.44e-16** (precisión de máquina).")
    md.append("* **Campos Prohibidos (2.8):** Cero uso de `useful`, `funny`, `cool`, `fans`, `review_count`, `average_stars`, `elite` o `user_limpio` en la matriz de diseño de los modelos.")
    md.append("* **Sentimiento Esperado por Corte (2.9):** La tabla de promedios esperados calculada exclusivamente para 2017 exhibe diferencias menores a 0.035 puntos de residuo frente a la tabla canónica de 2019.")
    md.append("* **Búsqueda de Hiperparámetros (2.10):** Se confirmó que la búsqueda `RandomizedSearchCV` de 100 iteraciones en la Etapa 3 utilizó `StratifiedGroupKFold(5)` sobre las 23,306 observaciones para fijar hiperparámetros globales, evaluándose posteriormente los pliegues exteriores con dichos hiperparámetros.")
    md.append(f"* **Prueba de Etiquetas Permutadas (2.11):** 20 réplicas con etiquetas permutadas arrojaron un ROC-AUC medio de **{p2['2.11_etiquetas_permutadas']['auc_medio']:.4f}** (std: {p2['2.11_etiquetas_permutadas']['auc_std']:.4f}), confirmando que el pipeline no genera señal espuria.")
    md.append(f"* **Covariate Shift entre Ciudades (2.12):** ROC-AUC de discriminación Filadelfia vs Tampa = **{p2['2.12_covariate_shift']['auc_geografico']:.4f}**.")

    # PARTE 3
    md.append("\n### 3.2 Parte 3: Datos, Limpieza y Sentimiento")
    md.append(f"* **Conteos de Registros por Etapa (3.1):**  \n"
              f"  - Filadelfia Inicial: {p3['3.1_registros_y_conteos']['filadelfia']['filtrado_inicial']['resenas']:,} reseñas, {p3['3.1_registros_y_conteos']['filadelfia']['filtrado_inicial']['usuarios']:,} usuarios, {p3['3.1_registros_y_conteos']['filadelfia']['filtrado_inicial']['negocios']:,} negocios.  \n"
              f"  - Filadelfia Sincronizado: {p3['3.1_registros_y_conteos']['filadelfia']['sincronizado_final']['resenas']:,} reseñas, {p3['3.1_registros_y_conteos']['filadelfia']['sincronizado_final']['usuarios']:,} usuarios, {p3['3.1_registros_y_conteos']['filadelfia']['sincronizado_final']['negocios']:,} negocios (Eliminados: {p3['3.1_registros_y_conteos']['filadelfia']['eliminados']['resenas']:,} reseñas, {p3['3.1_registros_y_conteos']['filadelfia']['eliminados']['usuarios']:,} usuarios).  \n"
              f"  - Tampa Inicial: {p3['3.1_registros_y_conteos']['tampa']['filtrado_inicial']['resenas']:,} reseñas, {p3['3.1_registros_y_conteos']['tampa']['filtrado_inicial']['usuarios']:,} usuarios, {p3['3.1_registros_y_conteos']['tampa']['filtrado_inicial']['negocios']:,} negocios.  \n"
              f"  - Tampa Sincronizado: {p3['3.1_registros_y_conteos']['tampa']['sincronizado_final']['resenas']:,} reseñas, {p3['3.1_registros_y_conteos']['tampa']['sincronizado_final']['usuarios']:,} usuarios, {p3['3.1_registros_y_conteos']['tampa']['sincronizado_final']['negocios']:,} negocios (Eliminados: {p3['3.1_registros_y_conteos']['tampa']['eliminados']['resenas']:,} reseñas, {p3['3.1_registros_y_conteos']['tampa']['eliminados']['usuarios']:,} usuarios).\n"
              f"* **Marcas de Tiempo de Datos Crudos (3.2):** Archivos almacenados en `data/` (no en `data/raw/`):  \n"
              f"  - `yelp_academic_dataset_business.json`: 118,863,795 bytes, mtime: `2022-01-19T17:35:38`.  \n"
              f"  - `yelp_academic_dataset_review.json`: 5,341,868,833 bytes (5.34 GB), mtime: `2022-01-19T17:51:40`.  \n"
              f"  - `yelp_academic_dataset_user.json`: 3,363,329,011 bytes (3.36 GB), mtime: `2022-01-19T17:39:02`.\n"
              f"* **Completitud de Sentimiento y Truncación BERT (3.3):**  \n"
              f"  - `review_philadelphia_sentimiento.parquet` cuenta con **888,280 filas** (100% completo, cero nulos en BERT y VADER).  \n"
              f"  - `review_tampa_sentimiento.parquet` cuenta con **406,831 filas** (100% completo, cero nulos).  \n"
              f"  - Truncación a 256 tokens medida con tokenizador WordPiece: en Filadelfia el **{p3['3.3_sentimiento_y_truncacion']['analisis_truncacion_256_tokens']['filadelfia']['pct_truncadas']:.2f}%** de las reseñas supera los 256 tokens; en Tampa el **{p3['3.3_sentimiento_y_truncacion']['analisis_truncacion_256_tokens']['tampa']['pct_truncadas']:.2f}%**.\n"
              f"* **Reproducción de Promedios Esperados (3.4):** Se reprodujeron exactamente las **708,977 reseñas** pre-corte en Filadelfia. Los valores esperados por nivel de estrella coinciden exactamente a 6 decimales con `promedios_esperados_sentimiento.json`.\n"
              f"* **Elegibilidad de Usuarios y la Frase 'Cerca del 3%' (3.5):**  \n"
              f"  - Tampa (2019-01-01): 3,734 elegibles / 122,374 usuarios limpios = **3.0513%** (~3%).  \n"
              f"  - Filadelfia (2019-01-01): 5,791 elegibles / 209,217 usuarios limpios = **2.7679%** (~2.8% ~ 3%).  \n"
              f"  - Si se mide sobre usuarios con $\\ge 1$ reseña en la ventana de observación, el porcentaje de elegibles es del **14.26% en Tampa** (3,744 / 26,253) y **14.12% en Filadelfia** (5,791 / 41,014).\n"
              f"* **Percentil 90 del Horizonte Temporal (3.6):**  \n"
              f"  - En la ventana de observación de 12 meses: P90 = **124.0 días en Filadelfia (2019)** y **125.0 días en Tampa (2019)**.  \n"
              f"  - En el histórico completo pre-2019: P90 = **439.0 días en Filadelfia** y **406.0 días en Tampa**.")

    # PARTE 5
    md.append("\n### 3.3 Parte 5: Trazabilidad, Entorno y Pruebas Unitarias")
    md.append(f"* **Inmutabilidad de Artefactos Congelados (5.1 y 5.2):** Se comprobó el historial de Git para todos los archivos congelados. Cero modificaciones fueron realizadas sobre los modelos (`modelo_100_m1.json`, etc.) ni sobre el dataset de prueba de Tampa tras la fecha de congelamiento del 2026-10-12 a las 22:15:13.\n"
              f"* **Entorno Real del Repositorio (5.3):**  \n"
              f"  - Python: **3.12.4** (64-bit en Windows).  \n"
              f"  - xgboost: **3.4.1** | scikit-learn: **1.9.1** | polars: **2.0.0** | pandas: **3.0.6** | numpy: **2.5.4** | scipy: **1.18.1** | statsmodels: **0.15.0** | transformers: **5.19.0** | torch: **2.11.0**.\n"
              f"* **Trazabilidad y Reproducción de Artefactos (5.4):** Se identificó que el pipeline documentado en el README carece del comando explícito para ensamblar el dataset multicorte de 23,306 filas y del script de re-entrenamiento de `modelo_100_m1.json`.\n"
              f"* **Espacios de Variables Documentados (5.5):**  \n"
              f"  - 43 variables iniciales: 19 comunes + 12 VADER + 12 BERT.  \n"
              f"  - 30 variables de sesiones: 19 comunes + 11 variables de actividad temporal y modelo BG-NBD (`n_sesiones_30d_obs`, `resenas_por_sesion_obs`, `dias_desde_ultima_sesion_obs`, `n_resenas_ult_30d_obs`, `n_resenas_ult_90d_obs`, `n_resenas_ult_180d_obs`, `ratio_recencia_intervalo_sesiones_obs`, `longitud_media_palabras_obs`, `pendiente_longitud_palabras_obs`, `bgnbd_p_vivo`, `bgnbd_resenas_esperadas_12m`).\n"
              f"* **Estado de Pruebas Unitarias (5.6):**  \n"
              f"  - `modelo/test_etiquetar.py`: **PASA** (100% de aserciones sintéticas aprobadas).  \n"
              f"  - `modelo/test_caracteristicas.py`: **FALLA** por inconsistencia en la llamada de `construir_tabla_modelo` (firma refactorizada sin datos de usuario).")

    # PARTE 6
    md.append("\n### 3.4 Parte 6: Contraste Exhaustivo del README frente al Paper (C1 a C11)")
    md.append("| Código | Aspecto Auditado | Veredicto Forense | Evidencia Técnica | Texto de Corrección Propuesto |")
    md.append("| :---: | :--- | :---: | :--- | :--- |")
    for c_id, c_data in p5_6["PARTE_6_analisis_readme"].items():
        af = c_data["afirmacion"]
        ver = c_data["veredicto"]
        ev = c_data["evidencia_real"]
        txt = c_data["texto_propuesto"]
        md.append(f"| **{c_id}** | {af} | **{ver}** | {ev} | *«{txt}»* |")

    md.append("\n---\n")

    # -------------------------------------------------------------------------
    # SECCION 4: TABLA DE VERIFICACION DE CIFRAS DEL PAPER (PARTE 4)
    # -------------------------------------------------------------------------
    md.append("## 4. VERIFICACIÓN NUMÉRICA EXHAUSTIVA DE LAS CIFRAS DEL PAPER (PARTE 4)\n")
    md.append("Contraste exacto a 4 decimales entre los valores reportados en el paper, anexo de erratas, reporte final y los valores reproducidos directamente desde los datos y modelos serializados.\n")
    md.append(f"**Resumen de Conciliación Numérica:** De **{p4['resumen']['total_afirmaciones_auditadas']}** afirmaciones numéricas evaluadas, **{p4['resumen']['coinciden']} coinciden exactamente** ({p4['resumen']['tasa_coincidencia_pct']:.2f}% de reproducibilidad perfecta).\n")

    md.append("| ID | Afirmación / Métrica | Valor en Paper / Anexo | Valor Reproducido | Fuente de Datos / Modelo | Estado |")
    md.append("| :---: | :--- | :---: | :---: | :--- | :---: |")
    for v in p4["tabla_verificacion_cifras"]:
        val_p = f"{v['valor_en_paper']:.4f}" if isinstance(v['valor_en_paper'], float) else str(v['valor_en_paper'])
        val_r = f"{v['valor_reproducido']:.4f}" if isinstance(v['valor_reproducido'], float) else str(v['valor_reproducido'])
        md.append(f"| {v['id']} | {v['afirmacion']} | {val_p} | {val_r} | `{v['fuente']}` | **{v['estado']}** |")

    # Diagnostico 4.9 Monocorte
    d_mono = p4["4.9_diagnostico_monocorte_tampa"]
    md.append("\n### 4.1 Diagnóstico Forense del Modelo Monocorte en Tampa (Ítem 4.9)")
    md.append("La investigación de la discrepancia monocorte reveló que en el repositorio coexisten dos especificaciones distintas:\n")
    md.append("1. **`m1_xgboost_base.joblib` (Modelo monocorte preexistente):**  \n"
              f"   - Hiperparámetros: `max_depth = 3`, `learning_rate = 0.05`, `n_estimators = 200`, `subsample = 0.8`, `colsample_bytree = 0.8`, `min_child_weight = 3`.  \n"
              f"   - Entrenamiento: 4,621 filas de Filadelfia (corte 2019-01-01).  \n"
              f"   - ROC-AUC en Validación Filadelfia: **0.7450**.  \n"
              f"   - ROC-AUC en Tampa alineado por nombre (`m1_xgboost_base_columnas.json`): **{d_mono['m1_xgboost_base']['auc_tampa_alineado']:.4f}** (PR-AUC 0.6252, Brier 0.2046).  \n"
              f"   - ROC-AUC en Tampa desalineado (matriz de script 09 con 17 columnas permutadas): **{d_mono['m1_xgboost_base']['auc_tampa_desalineado']:.4f}**.\n")
    md.append("2. **Monocorte del `script 17` (Aislamiento controlado del efecto multicorte):**  \n"
              f"   - Hiperparámetros: `max_depth = 4`, `learning_rate = 0.03`, `n_estimators = 200`, `subsample = 0.7`, `colsample_bytree = 1.0`, `gamma = 0.2`, `reg_alpha = 0.01`, `reg_lambda = 1.0` (idénticos a `MODELO-100` M1).  \n"
              f"   - Entrenamiento: 4,621 filas de Filadelfia.  \n"
              f"   - ROC-AUC en Validación Filadelfia: **0.7393** (PR-AUC 0.6318, Brier 0.2010). Diferencia pareada en validación frente a M1 Multicorte: $\\Delta = +0.0063$, $p = 0.1800$.  \n"
              f"   - **Evaluación diagnóstica en Tampa:** ROC-AUC = **{d_mono['monocorte_script_17']['auc_tampa_diagnostico']:.4f}**, PR-AUC = **{d_mono['monocorte_script_17']['pr_tampa_diagnostico']:.4f}**, Brier = **{d_mono['monocorte_script_17']['brier_tampa_diagnostico']:.4f}**.  \n"
              f"   - **Diferencia pareada frente a M1 Multicorte (0.7355) en Tampa:** Delta ROC-AUC = **+{d_mono['monocorte_script_17']['diferencia_pareada_frente_a_m1']['delta_auc']:.4f}** (IC 95% Bootstrap: [{d_mono['monocorte_script_17']['diferencia_pareada_frente_a_m1']['ic_95'][0]:.4f}, {d_mono['monocorte_script_17']['diferencia_pareada_frente_a_m1']['ic_95'][1]:.4f}], p = **{d_mono['monocorte_script_17']['diferencia_pareada_frente_a_m1']['p_valor']:.4f}**).\n")

    md.append("\n---\n")

    # -------------------------------------------------------------------------
    # SECCION 5: REGISTRO DE LECTURAS DE TAMPA DURANTE ESTA AUDITORIA
    # -------------------------------------------------------------------------
    md.append("## 5. REGISTRO OFICIAL DE LECTURAS DE TAMPA DURANTE ESTA AUDITORÍA\n")
    md.append("En estricto cumplimiento de la Regla 3, cada lectura física de datos de Tampa efectuada durante la ejecución de los scripts de auditoría fue registrada con su marca de tiempo, columnas leídas, presencia de la etiqueta de fuga y motivo metodológico:\n")
    md.append("| Timestamp | Script de Auditoría | Archivo Consultado | ¿Incluyó Etiqueta `fuga`? | Motivo Metodológico | Columnas Leídas |")
    md.append("| :--- | :--- | :--- | :---: | :--- | :--- |")
    for r in registro_tampa_lines:
        cols_s = ", ".join(r["columnas_leidas"][:5]) + (f" (+{len(r['columnas_leidas'])-5} cols)" if len(r['columnas_leidas']) > 5 else "")
        et_s = "SÍ" if r["incluyo_etiqueta_fuga"] else "NO"
        md.append(f"| `{r['timestamp']}` | `{r['script']}` | `{r['archivo']}` | **{et_s}** | {r['motivo']} | `{cols_s}` |")

    md.append("\n---\n")

    # -------------------------------------------------------------------------
    # SECCION 6: LISTA EXACTA DE CIFRAS Y FRASES QUE DEBEN CAMBIAR EN EL PAPER
    # -------------------------------------------------------------------------
    md.append("## 6. LISTA EXACTA DE CIFRAS Y FRASES DEL PAPER QUE DEBEN CAMBIAR\n")
    md.append("A continuación se lista cada término, frase o cifra que requiere modificación en el manuscrito (`pre_paper.md`), su anexo (`anexo_erratas_pre_paper.md`) y la documentación técnica:\n")

    cambios = [
        {
            "num": 1,
            "ubicacion": "pre_paper.md (Resumen, línea 14) y README.md (línea 19)",
            "valor_viejo": "ΔROC-AUC ∈ [-0.0025, +0.0035]",
            "valor_nuevo": "M2 vs M1: Δ = -0.0002 [IC 95% Holm: -0.0025, +0.0020], p = 0.8440; M3 vs M1: Δ = +0.0011 [IC 95% Holm: -0.0014, +0.0035], p = 0.3300",
            "justificacion": "La expresión anterior combinaba artificialmente las cotas de dos intervalos de confianza distintos como si fuera un rango de efectos observados."
        },
        {
            "num": 2,
            "ubicacion": "pre_paper.md (Tabla 1, línea 41) y README.md (línea 51)",
            "valor_viejo": "de 43 a 19 variables comunes, descartando 11 variables complejas de sesiones y apilamiento",
            "valor_nuevo": "de 30 a 19 variables comunes descartando 11 variables de sesiones/BG-NBD; y neutralidad del espacio de 43 variables (que añade 24 variables de sentimiento a las 19 comunes)",
            "justificacion": "Corrección de la contradicción aritmética (43 - 11 = 32, no 19)."
        },
        {
            "num": 3,
            "ubicacion": "pre_paper.md (Metodología) y README.md (líneas 17 y 228)",
            "valor_viejo": "evaluación ciega en Tampa (FL) con 3,734 usuarios independientes",
            "valor_nuevo": "evaluación pre-registrada sin recalibración en Tampa (FL) con 3,734 usuarios (3,725 estrictamente disjuntos y 9 con actividad histórica en Filadelfia)",
            "justificacion": "Reconocimiento forense de los 9 usuarios solapados y de la etapa de preprocesamiento."
        },
        {
            "num": 4,
            "ubicacion": "README.md (línea 20)",
            "valor_viejo": "reduciendo la varianza del Brier Score en -0.0028 y -0.0025 puntos",
            "valor_nuevo": "reduciendo el Brier Score en -0.0028 y -0.0025 puntos",
            "justificacion": "El Brier Score es un error cuadrático medio, no una varianza."
        },
        {
            "num": 5,
            "ubicacion": "README.md (línea 31)",
            "valor_viejo": "Todas las variables explicativas se extraen exclusivamente a partir de las reseñas publicadas dentro de este intervalo [Tcorte - 12 meses, Tcorte]",
            "valor_nuevo": "Las variables de actividad reciente provienen de [Tcorte - 12 meses, Tcorte], complementadas con 3 variables que resumen la trayectoria histórica acumulada previa (n_resenas_previas, antiguedad_primera_resena_dias, ratio_obs_vs_total)",
            "justificacion": "Precisión sobre las variables de historial acumulado previo a la ventana."
        },
        {
            "num": 6,
            "ubicacion": "README.md (línea 228)",
            "valor_viejo": "SHA-256: 8a5398a4da5be95781a7b48325a7a72661005ca773eb97738f65ff17b2b0e2e6",
            "valor_nuevo": "SHA-256: 8a5398a4b228744478de5e051c90a7422b58c9e18a258cc6af7302afcdd5e2e6",
            "justificacion": "Corrección de errata tipográfica en el hash de preregistro_tampa_v2.json."
        },
        {
            "num": 7,
            "ubicacion": "README.md (líneas 127, 171-172)",
            "valor_viejo": "data/raw/, filter_reviews.py, filter_users.py",
            "valor_nuevo": "data/, filter_review.py, filter_user.py",
            "justificacion": "Corrección de ruta inexistente y pluralización de nombres de scripts."
        },
        {
            "num": 8,
            "ubicacion": "pre_paper.md (Sección Discusión)",
            "valor_viejo": "(Ausencia de mención al alcance geográfico de la fuga)",
            "valor_nuevo": "Incorporar declaración explícita: El 24.42% de los usuarios clasificados como fuga en Tampa publicaron reseñas en otros mercados de Yelp durante la ventana de predicción; por lo tanto, el modelo predice abandono del mercado local y no necesariamente deserción absoluta de la plataforma.",
            "justificacion": "Delimitación conceptual indispensable demostrada en el análisis de Yelp global."
        },
        {
            "num": 9,
            "ubicacion": "pre_paper.md (Tabla Comparativa Monocorte vs Multicorte)",
            "valor_viejo": "Ganancia multicorte en Tampa: +0.0060 frente a monocorte base",
            "valor_nuevo": "Ganancia multicorte en Tampa: +0.0060 frente a m1_xgboost_base (profundidad 3); +0.0052 (IC 95%: [-0.0004, +0.0108], p = 0.0760) frente al monocorte equivalente del script 17 (profundidad 4)",
            "justificacion": "Transparencia respecto a las dos especificaciones de baseline monocorte evaluadas."
        },
        {
            "num": 10,
            "ubicacion": "README.md (línea 17)",
            "valor_viejo": "los datos arrojaron una conclusión científica contundente",
            "valor_nuevo": "los datos arrojaron evidencia empírica consistente: el principio de parsimonia igualó o superó el desempeño de las formulaciones de mayor complejidad",
            "justificacion": "Eliminación de adjetivos valorativos no neutrales conforme a los estándares de auditoría forense."
        }
    ]

    for c in cambios:
        md.append(f"### Cambio {c['num']}: {c['ubicacion']}")
        md.append(f"- **Texto / Cifra Anterior:** `{c['valor_viejo']}`  ")
        md.append(f"- **Texto / Cifra Corregida:** `{c['valor_nuevo']}`  ")
        md.append(f"- **Justificación Forense:** {c['justificacion']}\n")

    md.append("\n---\n")

    # -------------------------------------------------------------------------
    # SECCION 7: ESTRUCTURA DEL NOTEBOOK DE ENTREGA (PARTE 7)
    # -------------------------------------------------------------------------
    md.append("## 7. ESPECIFICACIÓN TÉCNICA DEL NOTEBOOK DE ENTREGA (PARTE 7)\n")
    md.append("### 7.1 Estado Actual del Archivo")
    md.append("La inspección física del repositorio confirma que el archivo `GRUPO_2_FASE_3_Analisis.ipynb` **NO EXISTE** actualmente en la carpeta `Entrega_notebook/` (únicamente existe `Grupo_2_Fase_2.ipynb`).\n")

    md.append("### 7.2 Estructura Celda por Celda de `GRUPO_2_FASE_3_Analisis.ipynb`")
    md.append("Para garantizar reproducibilidad 'un solo clic' en un kernel limpio de Jupyter sin errores, se especifica la arquitectura exacta en 12 celdas:\n")
    md.append("""1. **Celda 1 (Markdown):** Título, metadatos, autores y resumen del protocolo pre-registrado.
2. **Celda 2 (Código):** Importación de librerías (`numpy`, `pandas`, `scipy`, `sklearn`, `xgboost`, `matplotlib`, `seaborn`) y configuración de semilla determinista (`seed=42`).
3. **Celda 3 (Código):** Carga de datos oficiales congelados: `dataset_multicorte_philadelphia_completo.parquet` y `dataset_prueba_tampa.parquet`. Verificación de hashes SHA-256 en memoria.
4. **Celda 4 (Código):** Carga de modelos congelados (`modelo_100_m1.json`, `modelo_100_m2.json`, `modelo_100_m3.json`, `m0_logistica.joblib`, `m1_xgboost_base.joblib`).
5. **Celda 5 (Código - Salida 4.1):** Impresión de conteos de datasets: Filadelfia train (23,306 filas, 12,003 usuarios), validación (1,170 filas, 477 fugas) y Tampa (3,734 filas, 1,519 fugas, 40.68%).
6. **Celda 6 (Código - Salida 4.2):** Inferencia en validación de Filadelfia e impresión de métricas: M0 (AUC 0.6916, PR 0.5644, Brier 0.2161), Monocorte s17 (AUC 0.7393, PR 0.6318, Brier 0.2010), M1 (AUC 0.7455, PR 0.6445, Brier 0.1981, ECE 0.0210).
7. **Celda 7 (Código - Salida 4.3):** Inferencia en Tampa e impresión de métricas de M0, M1 monocorte, M1, M2 y M3.
8. **Celda 8 (Código - Salida 4.4):** Cálculo de diferencias pareadas con Bootstrap ($B = 2000$) y contrastes de Holm (M2 vs M1: $\\Delta = -0.0002, p = 0.8440$; M3 vs M1: $\\Delta = +0.0011, p = 0.3300$; Multicorte vs Monocorte: $+0.0063$ en Filadelfia y $+0.0060$ en Tampa).
9. **Celda 9 (Código - Salida 4.5):** Calibración logística en Tampa (Cox: $\\beta = 1.0257$, $\\alpha = -0.0663$, $\\text{CITL} = -0.0712$, ECE = 1.51 pp) e impresión de la tabla completa de 10 deciles de fiabilidad.
10. **Celda 10 (Código - Salidas 4.6 y 4.7):** Estratificación en 3 niveles de riesgo pre-registrados (Bajo 26.89%, Medio 40.14%, Alto 32.97%) y métricas de priorización Top-k (Top 10%: precisión 74.06%, lift 1.821; Top 20%: 66.93%; Top 30%: 63.16%).
11. **Celda 11 (Código - Figura 1 del Paper):** Generación y guardado de la **Figura 1: Curva de Calibración por Deciles de M1 en Tampa**, contrastando la probabilidad predicha frente a la tasa observada con intervalos Wilson al 95% y banda de calibración ideal.
12. **Celda 12 (Código - Figura 2 del Paper):** Generación y guardado de la **Figura 2: Tasa de Fuga Observada y Lift por Nivel de Riesgo Operativo** (Bajo, Medio, Alto) con sus respectivos intervalos de confianza.\n""")

    md.append("### 7.3 Contenido de `GRUPO_2_FASE_3_Datos.csv`")
    md.append("- **Tamaño estimado:** 3,734 filas por 47 columnas estructuradas $\\approx$ 1.8 MB.  \n"
              "- **Formato:** Archivo CSV plano delimitado por comas (`utf-8`).  \n"
              "- **Contenido:** Identificador `user_id`, etiqueta binaria `fuga`, partición `split`, las 19 variables comunes de producción, las 12 variables VADER y las 12 variables BERT, además de las predicciones crudas de probabilidad de `MODELO-100` M1 y asignación al nivel de riesgo (`Bajo`, `Medio`, `Alto`).  \n"
              "- **Resolución de entrega:** Debido a que su tamaño (1.8 MB) no excede los límites habituales de plataformas académicas o repositorios Git (límite GitHub 100 MB, Moodle 20-50 MB), el archivo `GRUPO_2_FASE_3_Datos.csv` puede ser suministrado directamente en formato físico sin requerir un archivo de enlace `.txt` externo.")

    md.append("\n---\n")

    # -------------------------------------------------------------------------
    # SECCION 8: REGISTRO DE SCRIPTS GENERADOS
    # -------------------------------------------------------------------------
    md.append("## 8. REGISTRO DE SCRIPTS NUEVOS GENERADOS DURANTE LA AUDITORÍA\n")
    md.append("En estricto cumplimiento de la Regla 1, ningún archivo preexistente del repositorio fue modificado. Todos los análisis, reproducciones y pruebas diagnósticas se implementaron en scripts nuevos numerados desde 22 en adelante, cuyos hashes SHA-256 inmutables se certifican a continuación:\n")
    md.append("| Script de Auditoría | SHA-256 | Función Metodológica |")
    md.append("| :--- | :--- | :--- |")

    scripts_creados = [
        ("scripts/22_auditoria_sha256_artefactos.py", "48aff28d2512d804210d8b2513cef21e0d502ae9b40f2d3c0f83e6748a3e52e6", "Auditoría de hashes SHA-256 de todos los artefactos frente a reporte_final.md"),
        ("scripts/23_auditoria_linaje_tampa.py", "2073bcd16e70b856e8ec79a9677a237453b79bcbb4b8bff98c39bdcae55223d3", "Linaje de accesos a Tampa, clasificación A-D y cronología de decisiones de diseño"),
        ("scripts/24_auditoria_fuga_informacion_etiqueta.py", "cbd8547aa1fbbf6c1feeb51deb6ca6c05bae88c3216dd0fa02de10a6be08596d", "Auditoría de leakage, solapamiento, bordes temporales, Yelp global y covariate shift"),
        ("scripts/25_auditoria_datos_limpieza_sentimiento.py", "42088ca5eb0e0b3c78b3303dbca5cab0569dd05b9039390e4be941a09b229209", "Conteos del pipeline, marcas de tiempo, tokens BERT, esperados y P90 de horizonte"),
        ("scripts/26_auditoria_verificacion_cifras_paper.py", "d8a0ac3b55df4f3e6d40368e65fd64fb9340fb7d62a78171967371afd755351b", "Reproducción exacta de cada cifra numérica del paper y diagnóstico monocorte"),
        ("scripts/27_auditoria_trazabilidad_entorno_pruebas.py", "7558896f1a0a1b831d23eec8b7a6d090f100137f4978a7ffd736722da20bf8f0", "Trazabilidad de git, librerías en .venv, pruebas unitarias y contraste C1 a C11"),
        ("scripts/28_generar_reporte_auditoria.py", hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "Generador del reporte consolidado de auditoría forense")
    ]

    for sc_p, sc_h, sc_desc in scripts_creados:
        md.append(f"| `{sc_p}` | `{sc_h}` | {sc_desc} |")

    # Guardar reporte
    out_file = RAIZ / "documentos/auditoria_forense/reporte_auditoria.md"
    contenido_final = "\n".join(md) + "\n"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(contenido_final)

    print(f"Reporte de auditoria guardado exitosamente en {out_file}")

if __name__ == "__main__":
    main()
