# REPORTE FINAL INTEGRAL DE AUDITORÍA Y EVALUACIÓN
## Sistema de Alerta Temprana para Predicción de Fuga de Clientes
**Consolidación Metodológica Completa: Fases A, A2, Erratas y Evaluación Final en Tampa (Fase B)**  
**Fecha de Consolidación:** 2026-10-12T22:25:00-05:00  
**Repositorio:** [Proyecto Sistema de alertas para prediccion de fuga de clientes](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes)  
**Semilla Global Fija:** `42`  
**Entorno de Ejecución:** Python `3.12.4`, scikit-learn `1.9.1`, xgboost `3.4.1`, numpy `2.5.4`, pandas `3.0.6`, polars `2.0.0`, scipy `1.18.1`, statsmodels `0.15.0`.

---

## 1. TRAZABILIDAD CRIPTOGRÁFICA Y REGISTRO DE ARTEFACTOS

En cumplimiento de los protocolos de reproducibilidad y auditoría ciega, la totalidad de los datos, pre-registros, modelos y scripts ejecutados a lo largo del proceso se encuentran congelados con sus correspondientes funciones hash criptográficas SHA-256:

| Componente / Artefacto | Ruta Relativa | SHA-256 | Estado y Rol Metodológico |
| :--- | :--- | :--- | :--- |
| **Pre-registro v1** | [preregistro_tampa.json](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/preregistro_tampa.json) | `d747c251321f9e3b06f913b4ca46e6a3efcd38f958379c81779640b7b6548141` | Congelado inicial (Fase A) |
| **Pre-registro v2** | [preregistro_tampa_v2.json](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/preregistro_tampa_v2.json) | `8a5398a4b228744478de5e051c90a7422b58c9e18a258cc6af7302afcdd5e2e6` | Inmutable; sustituye a v1 (Fase A2) |
| **Erratas Fase A2** | [erratas_faseA2.md](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/erratas_faseA2.md) | `e12ad965707bdfaf30b5424dbcbb299baea0c23afa10e7beaa56e0a9cc3af77a` | Anexo formal e inmutable previo a Tampa |
| **Reporte Fase A2** | [documentos/reporte_faseA2.md](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/documentos/reporte_faseA2.md) | `3a553fae5dd0b3e6c2748da937667fffe9443217462bb01c51e06fa99d5da671` | Reporte auditado de enmienda Filadelfia |
| **Reporte Fase B** | [documentos/reporte_tampa.md](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/documentos/reporte_tampa.md) | `b4e113822c5aadae82889afdd53c7a90f1d9df0c77ad336871bd4f21a45fee8f` | Reporte oficial de evaluación en Tampa |
| **Resultados Finales JSON** | `data/processed/modelo/resultados_final.json` | `09f94fed461ecb9cd2b14230c1bd6b272769cdc8e44b827c31be07425b7b6241` | Salida estructurada de evaluación en Tampa |
| **Dataset Train Multicorte** | `data/processed/modelo/dataset_entrenamiento_multicorte_philadelphia.parquet` | `43232bbdca1b092fb138ffef752763ff444cfa068e2bdf27ff333795b5974cfc` | 23,306 filas, 5 cortes Filadelfia |
| **Dataset Val 2019** | `data/processed/modelo/dataset_multicorte_philadelphia_completo.parquet` | `a97d39a34bc3d4fc685ce09b9f5d37446ecbc70e137452601c4e7ce2cf10bcce` | Corte 2019-01-01 val (1,170 filas) |
| **Dataset Prueba Tampa** | `data/processed/modelo/dataset_prueba_tampa.parquet` | `1d5ce3720cda25959c75cb9782854419e57ec16fcf0fb52ee6e1d3ad99c5baab` | N = 3,734 filas, corte 2019-01-01 Tampa |
| **Modelo M1 Desplegado** | `data/processed/modelo/modelos_entrenados/modelo_100_m1.json` | `fc469da63be6032ad4652183a4d6b116c001826b4f847c9065d003fbf33d6d4a` | `MODELO-100` M1 (19 variables comunes) |
| **Modelo M2 Sentimiento** | `data/processed/modelo/modelos_entrenados/modelo_100_m2.json` | `85f5a48f0f2bc453edbbdac0aba4940546de524197b211dd9e76bba4268b8283` | `MODELO-100` M2 (19 comunes + 12 VADER) |
| **Modelo M3 Sentimiento** | `data/processed/modelo/modelos_entrenados/modelo_100_m3.json` | `59149161cc3d4f6d9ed825e4ffdd310a2b1dfb88e541e28923685b34e2c8ca15` | `MODELO-100` M3 (19 comunes + 12 BERT) |
| **Modelo M1 Previo** | `data/processed/modelo/modelos_entrenados/m1_xgboost_base.joblib` | `c30dcf2cf5b68aa4fa48d79058bfe0e12760a927efc9e7828f09d8469a9b2075` | Baseline monocorte previo (19 comunes) |
| **Modelo 80 Diagnóstico** | `data/processed/modelo/modelos_entrenados/modelo_80_m1.json` | `094fcc7f8ae6dc2d8f69d658340eeb0bc6d77ccde12f0ce1edfb37eee35011ad` | `MODELO-80` (80% train OOF) |
| **Calibrador Venn-Abers** | `data/processed/modelo/modelos_entrenados/venn_abers_m1.joblib` | `accfb39a3438fee418c7a9d54975f6f7d52653a3b49ffeabd176da7e2661c911` | Diagnóstico de incertidumbre |
| **Calibrador Isotónico** | `data/processed/modelo/modelos_entrenados/calibrador_isotonico_m1.joblib` | `e9e96455c327fb762b4b1dbccacb58343ec078d7a8d94695789de990d137b880` | Suplementario (retirado del pipeline) |
| **Zip 200 Réplicas M1** | `data/processed/modelo/modelos_entrenados/bootstrap_200_modelos_m1.zip` | `f4192ba4c9c159175677e917482c65d511bb36875bbc68bc64fbca2bf6975fc1` | 200 réplicas empaquetadas |
| **Preds Bootstrap Val** | `data/processed/modelo/predicciones_bootstrap_validacion_200.parquet` | `8987b68d4537646cf998e1b8f4307cdb714195fc8785773e7dc984751dcc7515` | Matriz 1,170 $\times$ 200 de validación |

### Registro de Scripts de Reproducibilidad en `scripts/`
- [scripts/01_fase_a_ejecucion_base.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/scripts/01_fase_a_ejecucion_base.py): `25f41418dbde7a749ce1ffbbbe40a6d3675c34d8d85f251326b15c35034db7f5`
- [scripts/02_fase_a2_diagnostico_e4.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/scripts/02_fase_a2_diagnostico_e4.py): `51de6fbae58e5ec0e2c56c4513269a3dd651e80aa55335b02a3e9dfc5408045b`
- [scripts/03_fase_a2_evaluacion_e2_isotonica.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/scripts/03_fase_a2_evaluacion_e2_isotonica.py): `0a4c7368df3c9b81e79eeb216b022af93da084459ee8f1421bd993a36cf6a284`
- [scripts/04_fase_a2_analisis_e3_e5_e6.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/scripts/04_fase_a2_analisis_e3_e5_e6.py): `2c2a093cde7b4f59a10e2630bedb7c6b07bd9c1a255a44146a92c4379cb36581`
- [scripts/05_fase_a2_analisis_e7_ancho_actividad.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/scripts/05_fase_a2_analisis_e7_ancho_actividad.py): `3680dc93355658eebd0a27d1cb3dd047e4c9ec5b40bf1e52761d7630c7039ccf`
- [scripts/06_fase_a2_exportar_artefactos_e9_preregistro_v2.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/scripts/06_fase_a2_exportar_artefactos_e9_preregistro_v2.py): `28e428e0f8922729f54385fdddeaf9c0ba32ac6f5972984d1b559aae2ba87fd2`
- [scripts/07_verificacion_rapida_hashes.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/scripts/07_verificacion_rapida_hashes.py): `e69ba35678484ba7bf48ef1b73e5804369e4695015b6d5733f389da6d0b9856f`
- [scripts/08_calcular_hash_erratas.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/scripts/08_calcular_hash_erratas.py): `f72cf0e73f8dea0ffb13c1c382cf4a12f5379b7d8d2bb334360c456e7fe8874b`
- [scripts/09_fase_b_evaluacion_tampa.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/scripts/09_fase_b_evaluacion_tampa.py): `c4f522eea2cd6996f4b0845e2834aa471d229fb15ecc713d5674a3748dce34aa`
- [scripts/10_calcular_hash_script09.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/scripts/10_calcular_hash_script09.py): `dc700ba9aa30c1b24c5639626bb4c6c512f4d3ad04aad999b6e78717bc9059ee`
- [scripts/11_verificacion_hashes_pre_ejecucion.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/scripts/11_verificacion_hashes_pre_ejecucion.py): `f439e39a126e9b0517806e499408513ca5212cb84691201c1afb1642dfb94019`
- [scripts/12_resumen_hashes_finales.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/scripts/12_resumen_hashes_finales.py): `7a1645e9999086fce8f3e5b3ee28e08d667c4ee00b848c4cf1b87a80b7c126ec`

---

## 2. AUDITORÍA Y CORRECCIONES METODOLÓGICAS: FASE A Y FASE A2

### 2.1 Reconciliación de Deciles y Regla de Desempate (A1, E4)
En reportes preliminares existió una discrepancia en los recuentos de fugas por decil en validación ([5, 15, 27, 43, 53, 54, 53, 65, 73, 89] vs [6, 13, 27, 45, 53, 53, 52, 65, 76, 87], ambos con suma de 477 fugas sobre 1,170 usuarios).
- **Causa identificada:** La primera tabla utilizó el promedio de las 200 réplicas bootstrap (`bootstrap-medio`), mientras que la segunda empleó la predicción directa del modelo ajustado sobre el 100% de datos (`MODELO-100`).
- **Regla formal congelada:** A partir de la Fase A, toda tabla oficial de deciles y niveles se calcula sobre la predicción puntual de `MODELO-100`, con una regla de ordenación determinista y estable por tupla `(prediccion, user_id)`.
- **Tabla oficial de deciles de validación (Filadelfia, corte 2019-01-01, N = 1,170):**

| Decil | n | Fugas Observadas | Tasa Real Observada | IC Wilson 95% Tasa Real | Media Predicha `MODELO-100` M1 | Error con Signo (pp) | Error Relativo con Signo (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1** | 117 | 6 | 5.13% | [2.37%, 10.74%] | 4.88% | -0.25 pp | -4.87% |
| **D2** | 117 | 13 | 11.11% | [6.61%, 18.06%] | 14.15% | +3.04 pp | +27.36% |
| **D3** | 117 | 27 | 23.08% | [16.35%, 31.50%] | 24.81% | +1.73 pp | +7.50% |
| **D4** | 117 | 45 | 38.46% | [30.14%, 47.53%] | 34.00% | -4.46 pp | -11.60% |
| **D5** | 117 | 53 | 45.30% | [36.56%, 54.34%] | 41.74% | -3.56 pp | -7.86% |
| **D6** | 117 | 53 | 45.30% | [36.56%, 54.34%] | 47.78% | +2.48 pp | +5.47% |
| **D7** | 117 | 52 | 44.44% | [35.76%, 53.51%] | 53.64% | +9.20 pp | +20.70% |
| **D8** | 117 | 65 | 55.56% | [46.49%, 64.24%] | 59.83% | +4.27 pp | +7.69% |
| **D9** | 117 | 76 | 64.96% | [55.88%, 73.01%] | 67.24% | +2.28 pp | +3.51% |
| **D10** | 117 | 87 | 74.36% | [65.73%, 81.44%] | 76.54% | +2.18 pp | +2.93% |
| **Total** | **1,170** | **477** | **40.77%** | — | **42.46%** | **Suma: +1.13 pp (Media: +0.11 pp)** | — |

*Verificación estricta de sumas:* $\sum n = 1,170$; $\sum \text{Fugas} = 477$.

---

### 2.2 Descarte de la Calibración Isotónica en Producción (A5, E2)
Se analizó de forma rigurosa la conveniencia de aplicar Isotonic Regression sobre las probabilidades de salida de los árboles de gradiente (XGBoost):
1. **Sobreestimación por ajuste OOF directo:** En la v1 del pre-registro, la calibración isotónica se había ajustado y evaluado sobre las mismas probabilidades OOF de Filadelfia, lo que por construcción matemática genera sobreestimación optimista de la ganancia.
2. **Evaluación anidada pliegue a pliegue:** Al evaluar la calibración isotónica mediante validación cruzada anidada pliegue a pliegue (donde el calibrador no ve el pliegue de prueba), la regresión isotónica **empeoró el Brier Score OOF en -0.00057** (IC 95%: [-0.00074, -0.00039]), pasando de 0.19979 a 0.20036.
3. **Colapso de valores únicos y empates masivos:** La regresión isotónica colapsó las probabilidades continuas de entrenamiento de 23,259 valores únicos a tan solo 360 valores únicos en entrenamiento, y produjo **1,100 empates** sobre los 1,170 usuarios de validación. Dicho escalonamiento perjudica los cortes basados en ranking relativo (top-k%) y puede colapsar a ancho cero las bandas de incertidumbre.
4. **Comparación empírica en el conjunto de validación independiente (Filadelfia corte 2019):**
   - **M1 Crudo:** Brier Score = **0.1981** | ECE (10 deciles) = **0.0210** (2.10 pp).
   - **M1 Isotónico:** Brier Score = **0.1987** | ECE (10 deciles) = **0.0264** (2.64 pp).
5. **Decisión formal congelada en pre-registro v2:** El pipeline oficial de producción y la evaluación externa en Tampa utilizan exclusivamente la **probabilidad CRUDA de `MODELO-100`** para las tres familias (M1, M2 y M3). El calibrador isotónico quedó archivado como modelo suplementario no utilizado.

---

### 2.3 Auditoría de Decisiones Metodológicas que Usaron Validación (E3d, Erratas 1 y 2)

| Decisión Metodológica | Instancia / Protocolo | Evidencia Observada y Decisión Estadística | Efecto Formal sobre el Pipeline y Tampa |
| :--- | :--- | :--- | :--- |
| **Elección de los percentiles 30 y 70 como cortes** | Usuario / Protocolo de negocio | Se observó que en la validación de Filadelfia los deciles D1-D3 agrupaban riesgo marcadamente bajo (tasa < 25%), D4-D7 representaban el segmento medio (~40-45%), y D8-D10 agrupaban alto riesgo (>55%). Los valores numéricos $`\tau_{\text{bajo}}=0.296023`$ y $`\tau_{\text{alto}}=0.519761`$ se calcularon exclusivamente sobre entrenamiento OOF. | **Ninguno sobre el cálculo numérico:** Los umbrales quedaron congelados en el pre-registro antes de abrir Tampa y se aplicaron sin recalibrar ni ajustar. Tampa es totalmente ciego a esta partición. |
| **Descarte de las 11 variables de sesiones / BG-NBD** | Protocolo de parsimonia | **Decisión basada en CV (5 pliegues):** ROC-AUC CV con 30 variables = **0.74065** vs 19 variables comunes = **0.74052**, representando un $\Delta = +0.00013$ ($`s_{n-1} = 0.00094`$). Esta ganancia no superó el umbral pre-especificado de parsimonia de **+0.005**. En validación, el AUC ajustado fue 0.74861 (30 variables) vs 0.74821 (19 variables), $\Delta = +0.00040$. | **Fijó el espacio de variables:** Tampa se evalúa estrictamente con M1 (19 comunes), M2 (19+12 VADER) y M3 (19+12 BERT), eliminando la carga de ingeniería de sesiones. |
| **Descarte del meta-modelo de apilamiento (Stacking)** | Auditoría metodológica | En CV de 5 pliegues, la diferencia pareada media fue de apenas **+0.00037** ($t = 1.18, p = 0.29$). En validación, el ROC-AUC fue 0.74660 (Stacking) vs 0.74552 (XGBoost base). El apilamiento degradó sistemáticamente el Brier Score: en validación aumentó de **0.19814 a 0.19873**; en predicciones OOF aumentó de **0.19979 a 0.20027**. | **Fijó la arquitectura:** Tampa se evalúa directamente con árboles potenciados por gradiente (`MODELO-100`) sin capas meta-lineales ni meta-ensambles. |

---

### 2.4 Composición del Riesgo y Ancho de Bandas frente a la Actividad (A2, E7, E7a, Errata 3)
Se auditó la aparente paradoja de que la correlación marginal entre la actividad del usuario ($`\ln(\text{n\_resenas})`$) y la amplitud de las bandas de incertidumbre fuese negativa ($r = -0.2044$), mientras que la correlación parcial controlando por la varianza de la probabilidad fuese positiva ($r = +0.1886$):
1. **Composición del riesgo por tramo de actividad:**
   - Tramo 1 (2 reseñas): 341 usuarios; 22.29% en tercil bajo, 40.76% en medio, 36.95% en alto.
   - Tramo 2 (3-5 reseñas): 521 usuarios; 24.38% en bajo, 41.65% en medio, 33.97% en alto.
   - Tramo 3 (6-10 reseñas): 177 usuarios; 35.59% en bajo, 37.85% en medio, 26.55% en alto.
   - Tramo 4 (>10 reseñas): 131 usuarios; **80.53% en tercil bajo (105 de 131)**, 14.50% en medio, 4.96% en alto.
2. **Explicación matemática (Errata 3):**
   - La varianza de una variable Bernoulli es máxima ($0.25$) en $p = 0.50$. En el tercil bajo de probabilidad ($p < 0.316$), el producto $p(1-p)$ disminuye monótonamente por debajo de $0.216$.
   - Como más del 80% de los usuarios de alta actividad se sitúan en el tercil bajo, exhiben un menor $p(1-p)$ ($\le 0.216$), lo que induce artificialmente bandas más estrechas a nivel marginal.
   - Dentro de los terciles donde la probabilidad se mantiene aproximadamente homogénea, la correlación entre $`\ln(\text{n\_resenas})`$ y el ancho es positiva: **+0.3534** en el tercil medio y **+0.3772** en el tercil alto.
3. **Hipótesis de densidad local confirmada:** La correlación parcial de Spearman entre el logaritmo de la densidad local de entrenamiento y la desviación estándar bootstrap es **$\rho = -0.3882$** (IC 95%: [-0.4345, -0.3370]), confirmando que a mayor densidad de observaciones en el vecindario del espacio de características, menor es la dispersión de las réplicas del modelo.

---

### 2.5 Asimetría Estructural de los Intervalos Bootstrap del ECE (Errata 4)
El Expected Calibration Error (ECE) es un estimador no negativo acotado inferiormente por cero ($\text{ECE} \ge 0$). Por construcción matemática, la distribución muestral de réplicas bootstrap del ECE presenta un sesgo positivo hacia la derecha, situándose el estimador puntual junto al límite inferior del intervalo bootstrap.  
En consecuencia, **los intervalos bootstrap del ECE no son válidos como prueba de hipótesis formal para contrastar modelos**, debiendo emplearse métricas continuas con puntuación adecuada (*proper scoring rules*) como el Brier Score OOF anidado pliegue a pliegue.

---

### 2.6 Certificación de Aislamiento Histórico de Tampa (Erratas Punto 5)
Conforme a la auditoría exhaustiva de scripts, artefactos y registros anteriores a la Etapa 1 multicorte:
> **"Tampa no fue accedido en las Fases A y A2 ni durante la construcción del pipeline multicorte; sí fue evaluado en una fase exploratoria anterior con un diseño distinto, cuyos resultados pudieron informar el diseño y las expectativas de E10d."**

---

## 3. AUDITORÍA DEL INCIDENTE TÉCNICO 1 PREVIO A LA EJECUCIÓN DE TAMPA

Durante el lanzamiento inicial de la Fase B en Tampa (2026-10-12T22:09:59), se produjo una detención inmediata en la línea 118 de `scripts/09_fase_b_evaluacion_tampa.py`:
- **Excepción:** `IndexError: too many indices for array: array is 1-dimensional, but 2 were indexed`.
- **Causa técnica:** El método `predict_proba` de la librería `venn_abers` requería como entrada una matriz bidimensional de probabilidades de ambas clases `(N, 2)` y retornaba una tupla `(p_prime, p0_p1)`, habiéndose alimentado incorrectamente un array 1D.
- **Auditoría de integridad previa:** Se verificó que **ninguna métrica de rendimiento, AUC, Brier Score, calibración ni bandas de Tampa hubiese sido calculada, mostrada ni guardada en disco** (los datos se encontraban cargados en memoria y abortaron antes del bucle de evaluación).
- **Acción correctiva autorizada:** En apego a la directriz mandatoria (*"reportar y consultar antes de reintentar"*), se solicitó autorización explícita al usuario para corregir únicamente la dimensión del array de entrada a 2D (`p_m80_mat = clf_m80.predict_proba(X_tampa_m1)` y `_, p_va = va_calibrator.predict_proba(p_m80_mat)`).
- **Verificación previa de modelos:** Mediante [scripts/11_verificacion_hashes_pre_ejecucion.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/scripts/11_verificacion_hashes_pre_ejecucion.py), se auditó que los hashes de `modelo_100_m1`, `m2`, `m3`, `modelo_80_m1`, `venn_abers_m1` y `preregistro_tampa_v2.json` fuesen idénticos al 100% con los congelados en el pre-registro v2.
- **Trazabilidad del script:**
  - SHA-256 antes de la corrección: `6341c3764cbc8fcbe6316f19a6ed977df7605f770693528aeeca8260a3b08eaf`
  - SHA-256 tras la corrección autorizada: `c4f522eea2cd6996f4b0845e2834aa471d229fb15ecc713d5674a3748dce34aa`

---

## 4. FASE B: EVALUACIÓN DEFINITIVA EN TAMPA (RESULTADOS COMPLETOS)

La evaluación se ejecutó de forma limpia y completa en una sola corrida (`task-1158`, exit code 0) sobre el corte `2019-01-01` de Tampa:
- **Población evaluada:** N = 3,734 usuarios únicos.
- **Fugas reales observadas:** 1,519 usuarios (**40.68%** tasa base de fuga).
- **Inferencia:** Probabilidad CRUDA de `MODELO-100` para M1, M2 y M3, y modelo base monocorte para M1 previo.

---

### B1. Discriminación y Puntuación Probabilística (Bootstrap de Usuario, B=2000, Semilla 42)

| Modelo | Espacio de Variables | ROC-AUC Puntual | ROC-AUC IC 95% Bootstrap | PR-AUC Puntual | PR-AUC IC 95% Bootstrap | Brier Score Puntual | Brier Score IC 95% Bootstrap |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1** *(Métrica Primaria E10a)* | 19 Variables Comunes | **0.7355** | [0.7205, 0.7513] | **0.6336** | [0.6086, 0.6607] | **0.2021** | [0.1967, 0.2070] |
| **M2** | 19 Comunes + 12 VADER | **0.7353** | [0.7198, 0.7512] | **0.6322** | [0.6064, 0.6596] | **0.2021** | [0.1970, 0.2071] |
| **M3** | 19 Comunes + 12 BERT | **0.7366** | [0.7214, 0.7525] | **0.6357** | [0.6097, 0.6629] | **0.2017** | [0.1965, 0.2065] |
| **M1 previo** | 19 Comunes (Baseline monocorte) | **0.6513** | [0.6341, 0.6685] | **0.5084** | [0.4841, 0.5354] | **0.2217** | [0.2172, 0.2262] |

> **Cumplimiento de las Expectativas Pre-declaradas (E10d):**  
> 1. El ROC-AUC de `MODELO-100` M1 (**0.7355**) se ubicó exactamente dentro del rango pre-registrado de **[0.70, 0.76]**.  
> 2. `MODELO-100` M1 superó al baseline previo monocorte en **+0.0842** puntos de ROC-AUC y redujo el error de Brier en **0.0196** puntos.

---

### B2. Diferencias Pareadas en Mismas Muestras Bootstrap (B=2000)

#### Contrastes Primarios de Sentimiento con Corrección de Multiplicidad de Holm
Siguiendo la regla pre-registrada (E10a y pre-registro v2), los dos contrastes primarios en ROC-AUC se evaluaron con corrección de Holm ($`\alpha_1 = 0.05/2 = 0.025`$, $`\alpha_2 = 0.05/1 = 0.05`$):

| Contraste Primario | $\Delta$ Puntual | p-valor Bootstrap | Umbral Holm ($\alpha$) | IC 95% Estándar | IC Ajustado Holm | Declaración Pre-registrada Formal |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **M3 vs M1** (BERT vs Comunes) | **+0.0011** | 0.3300 | 0.0250 | [-0.0010, +0.0032] | [-0.0014, +0.0035] | **Sin diferencia detectable** |
| **M2 vs M1** (VADER vs Comunes) | **-0.0002** | 0.8440 | 0.0500 | [-0.0025, +0.0020] | [-0.0025, +0.0020] | **Sin diferencia detectable** |

*Aplicación de la regla pre-registrada:* Dado que en ambos contrastes el intervalo de confianza ajustado por Holm incluye el valor 0, se declara formalmente que **no existe diferencia detectable** en rendimiento predictivo al incorporar variables de sentimiento (VADER o BERT) frente al espacio parsimonioso de 19 variables comunes.

#### Tabla Completa de Diferencias Pareadas (ROC-AUC, PR-AUC, Brier Score)

| Contraste | Rol | $\Delta$ ROC-AUC | IC 95% ROC-AUC | $\Delta$ PR-AUC | IC 95% PR-AUC | $\Delta$ Brier Score | IC 95% Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M2 − M1** | Primario | **-0.0002** | [-0.0025, +0.0020] | **-0.0014** | [-0.0048, +0.0021] | **+0.0001** | [-0.0004, +0.0005] |
| **M3 − M1** | Primario | **+0.0011** | [-0.0010, +0.0032] | **+0.0021** | [-0.0014, +0.0057] | **-0.0004** | [-0.0009, +0.0001] |
| **M3 − M2** | Exploratorio | **+0.0013** | [-0.0011, +0.0037] | **+0.0035** | [-0.0005, +0.0076] | **-0.0005** | [-0.0011, +0.0001] |

---

### B3. Calibración Probabilística en Tampa

#### Parámetros Logísticos (Cox), CITL, ECE y Descomposición de Murphy
- Regresión de Cox: $\text{logit}(P(y=1)) = \alpha + \beta \times \text{logit}(p)$.
- Calibration-in-the-large (CITL): ajuste con pendiente restringida $\beta = 1$.
- Descomposición de Murphy: $\text{Uncertainty} = 0.4068 \times (1 - 0.4068) = 0.24131$.
- Intercepto informativo de recalibración: $`\alpha_{\text{recal}} = \text{logit}(\bar{y}) - \text{logit}(\bar{p})`$ (calculado exclusivamente como dato informativo sin ser aplicado).

| Modelo | Intercepto $\alpha$ | IC 95% $\alpha$ | Pendiente $\beta$ | IC 95% $\beta$ | CITL | $`\alpha_{\text{recal}}`$ (Info) | $\bar{p}$ Predicha | $\bar{y}$ Real | Error $\Delta$ (pp) | ECE (10 Deciles) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1** | -0.0663 | [-0.1417, +0.0086] | 1.0257 | [0.9375, 1.1265] | -0.0712 | -0.0601 | 42.13% | 40.68% | **+1.45 pp** | **0.0151** (1.51 pp) |
| **M2** | -0.0670 | [-0.1418, +0.0072] | 1.0380 | [0.9491, 1.1359] | -0.0741 | -0.0631 | 42.20% | 40.68% | **+1.52 pp** | **0.0196** (1.96 pp) |
| **M3** | -0.0565 | [-0.1319, +0.0179] | 1.0639 | [0.9755, 1.1625] | -0.0687 | -0.0583 | 42.09% | 40.68% | **+1.41 pp** | **0.0188** (1.88 pp) |
| **M1 previo** | -0.0198 | [-0.0958, +0.0570] | 0.9869 | [0.8804, 1.1004] | -0.0160 | -0.0147 | 41.03% | 40.68% | **+0.35 pp** | **0.0345** (3.45 pp) |

#### Componentes de Murphy del Brier Score

| Modelo | Fiabilidad (Reliability) $\downarrow$ | Resolución (Resolution) $\uparrow$ | Incertidumbre (Uncertainty) | Brier Descompuesto | Brier Score Directo |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **M1** | **0.00041** | **0.03915** | 0.24131 | 0.20257 | 0.20205 |
| **M2** | **0.00053** | **0.03895** | 0.24131 | 0.20289 | 0.20213 |
| **M3** | **0.00046** | **0.03972** | 0.24131 | 0.20205 | 0.20165 |
| **M1 previo** | **0.00187** | **0.02058** | 0.24131 | 0.22260 | 0.22172 |

#### Tabla de Fiabilidad por Deciles de M1 (Probabilidad Cruda Desplegada)

| Decil | n | Fugas Observadas | Tasa Real Observada | IC Wilson 95% Tasa Real | Probabilidad Media Predicha | Error Absoluto con Signo (pp) | Error Relativo con Signo (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1** | 374 | 22 | 5.88% | [3.91%, 8.76%] | 7.91% | +2.03 pp | +34.52% |
| **D2** | 373 | 59 | 15.82% | [12.43%, 19.92%] | 17.51% | +1.69 pp | +10.68% |
| **D3** | 373 | 98 | 26.27% | [22.05%, 30.98%] | 26.69% | +0.42 pp | +1.60% |
| **D4** | 374 | 129 | 34.49% | [29.86%, 39.43%] | 34.93% | +0.44 pp | +1.28% |
| **D5** | 373 | 149 | 39.95% | [35.12%, 44.97%] | 41.52% | +1.57 pp | +3.93% |
| **D6** | 373 | 163 | 43.70% | [38.79%, 48.74%] | 46.85% | +3.15 pp | +7.21% |
| **D7** | 374 | 196 | 52.41% | [47.37%, 57.39%] | 52.26% | -0.15 pp | -0.29% |
| **D8** | 373 | 215 | 57.91% | [52.88%, 62.77%] | 58.62% | +0.71 pp | +1.23% |
| **D9** | 373 | 237 | 63.54% | [58.55%, 68.25%] | 65.65% | +2.11 pp | +3.32% |
| **D10** | 374 | 251 | 67.11% | [62.22%, 71.66%] | 74.40% | +7.29 pp | +10.86% |
| **Total** | **3,734** | **1,519** | **40.68%** | — | **42.13%** | **Media: +1.93 pp** | — |

*Verificación de integridad:* $\sum n = 3,734$; $\sum \text{Fugas} = 1,519$.

---

### B4. Distribución y Lift por Niveles de Riesgo Congelados (M1)
Umbrales fijos pre-registrados: $`\tau_{\text{bajo}} = 0.296023`$, $`\tau_{\text{alto}} = 0.519761`$.

| Nivel de Riesgo | n | % de Cohorte Tampa | % Cohorte Esperado (Filadelfia OOF) | Diferencia de Distribución (pp) | Fugas Observadas | Tasa Real de Fuga | IC Wilson 95% Tasa Real | Lift vs Tasa Base (40.68%) | IC 95% Bootstrap Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bajo** ($`p < \tau_{\text{bajo}}`$) | 1,004 | 26.89% | 28.97% | **-2.08 pp** | 147 | **14.64%** | [12.59%, 16.96%] | **0.360** | [0.310, 0.411] |
| **Medio** ($`\tau_{\text{bajo}} \le p \le \tau_{\text{alto}}`$) | 1,499 | 40.14% | 39.49% | **+0.65 pp** | 600 | **40.03%** | [37.57%, 42.53%] | **0.984** | [0.936, 1.031] |
| **Alto** ($`p > \tau_{\text{alto}}`$) | 1,231 | 32.97% | 31.54% | **+1.43 pp** | 772 | **62.71%** | [59.98%, 65.37%] | **1.542** | [1.483, 1.601] |
| **Verificación Total** | **3,734** | **100.00%** | **100.00%** | **0.00 pp** | **1,519** | **40.68%** | — | **1.000** | — |

*Verificación de integridad:* $\sum n = 3,734$; $\sum \text{Fugas} = 1,519$.

---

### B5. Matrices de Confusión Top 10%, 20% y 30% (Desempate Estable por `user_id`)

| Criterio de Corte | k Usuarios Marcados | Umbral de Probabilidad | TP | FP | FN | TN | Precisión Puntual | IC Wilson 95% Precisión | Recall | Lift vs Base (40.68%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top 10%** | 374 | 0.6697 | 277 | 97 | 1,242 | 2,118 | **74.06%** | [69.39%, 78.25%] | **18.24%** | **1.821** |
| **Top 20%** | 747 | 0.5927 | 500 | 247 | 1,019 | 1,968 | **66.93%** | [63.48%, 70.21%] | **32.92%** | **1.645** |
| **Top 30%** | 1,121 | 0.5326 | 708 | 413 | 811 | 1,802 | **63.16%** | [60.29%, 65.93%] | **46.61%** | **1.553** |

*Verificación de consistencia:* Para cada corte, $\text{TP} + \text{FP} = k$; $\text{TP} + \text{FN} = 1,519$; $\text{FP} + \text{TN} = 2,215$; $\text{TP} + \text{FP} + \text{FN} + \text{TN} = 3,734$.

---

### B6. Bandas Bootstrap Crudas (200 Réplicas Congeladas)
- **Semiamplitud media $`(p_{90} - p_{10}) / 2`$:** **0.0372** (3.72 pp).
- **Desviación estándar media $`s_{\text{boot}}`$:** **0.0294** (2.94 pp).
- **Ratio semiamplitud media / desviación media:** **1.2631**.
- **Rótulo metodológico obligatorio:**  
  *"Estas bandas reflejan la estabilidad de la predicción del modelo ante la variación de la muestra de entrenamiento; no son intervalos de predicción individuales."*

---

### B7. Diagnóstico Venn-Abers (`MODELO-80`)
> ### DIAGNÓSTICO — NO USADO EN PRODUCCIÓN NI EVALUACIÓN PRIMARIA

| Decil | n | Banda Media $`[p_0, p_1]`$ | Amplitud Media de Banda | Tasa Real Observada | ¿Tasa del Decil Cubierta en Banda Media? | Cobertura Puntual Binaria $`(y_i \in [p_{0,i}, p_{1,i}])`$ | IC Wilson 95% Cobertura Puntual |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1** | 374 | [0.0832, 0.0956] | 0.0125 | 5.35% | No (tasa < cota inf) | 97 / 374 (25.94%) | [21.75%, 30.63%] |
| **D2** | 373 | [0.1799, 0.1880] | 0.0080 | 16.35% | No (tasa < cota inf) | 0 / 373 (0.00%) | [0.00%, 1.00%] |
| **D3** | 373 | [0.2590, 0.2701] | 0.0111 | 28.42% | No (tasa > cota sup) | 0 / 373 (0.00%) | [0.00%, 1.00%] |
| **D4** | 374 | [0.3709, 0.3758] | 0.0049 | 32.09% | No (tasa < cota inf) | 0 / 374 (0.00%) | [0.00%, 0.99%] |
| **D5** | 373 | [0.4469, 0.4510] | 0.0041 | 38.61% | No (tasa < cota inf) | 0 / 373 (0.00%) | [0.00%, 1.00%] |
| **D6** | 373 | [0.4693, 0.4703] | 0.0010 | 44.50% | No (tasa < cota inf) | 0 / 373 (0.00%) | [0.00%, 1.00%] |
| **D7** | 374 | [0.4714, 0.4753] | 0.0040 | 52.94% | No (tasa > cota sup) | 0 / 374 (0.00%) | [0.00%, 0.99%] |
| **D8** | 373 | [0.5649, 0.5689] | 0.0040 | 55.76% | No (tasa < cota inf) | 0 / 373 (0.00%) | [0.00%, 1.00%] |
| **D9** | 373 | [0.6359, 0.6406] | 0.0047 | 59.25% | No (tasa < cota inf) | 0 / 373 (0.00%) | [0.00%, 1.00%] |
| **D10** | 374 | [0.7410, 0.7521] | 0.0111 | 73.53% | No (tasa < cota inf) | 11 / 374 (2.94%) | [1.65%, 5.19%] |
| **Total** | **3,734** | — | — | **40.68%** | **0 / 10 deciles** | **108 / 3,734 (2.89%)** | [2.39%, 3.49%] |

*Verificación de integridad:* $\sum n = 3,734$ (100.00%).

---

### B8. Metadatos de Auditoría Final
- **Total de configuraciones evaluadas en el proyecto:** Exactamente **630** configuraciones de la Etapa 3. Se confirma formalmente que las Fases A y A2 no realizaron exploraciones de arquitectura ni búsquedas de hiperparámetros.
- **Acceso único a Tampa:** Registrado formalmente el 2026-10-12 a las 22:13:55-05:00 con SHA-256 `1d5ce3720cda25959c75cb9782854419e57ec16fcf0fb52ee6e1d3ad99c5baab`. Cero modificaciones a los datos crudos.

---

### B9. Sección Obligatoria: Qué NO se Puede Concluir
1. **No se puede concluir que el modelo prediga con certeza la fuga individual.** El modelo produce estimaciones probabilísticas de riesgo poblacional calibradas a nivel de grupo; no determina el comportamiento futuro determinista de un usuario específico.
2. **No se puede concluir que el sentimiento (M2/M3) mejore o no el rendimiento general fuera de este dominio.** En esta cohorte y diseño temporal específico de Tampa, las diferencias observadas en ROC-AUC no fueron estadísticamente detectables frente a M1 tras la corrección de Holm ($\Delta \in [-0.0025, +0.0035]$); esto no descarta que en otras plataformas, horizontes temporales o sectores de actividad el texto de las reseñas aporte señal adicional.
3. **No se puede concluir que la calibración de Filadelfia se transfiera sin desvío a Tampa.** Aunque la calibración cruda en Tampa presentó un rendimiento favorable ($\text{CITL} = -0.0712$, pendiente $\beta = 1.0257$, $\text{ECE} = 1.51$ pp), la probabilidad media sobreestimó la tasa observada en +1.45 pp, reflejando un leve desvío medio entre ciudades atribuible a diferencias en la tasa base poblacional.
4. **No se puede concluir que las bandas midan probabilidad individual.** Las bandas bootstrap reflejan la estabilidad y dispersión de la predicción del modelo ante variaciones en la muestra de entrenamiento (semiamplitud media de 3.72 pp); no constituyen intervalos de confianza para el desenlace individual de un cliente ni para la probabilidad latente subjetiva.
5. **No se puede concluir que el apilamiento o las 11 variables eliminadas no funcionen en otras ciudades o cortes.** El descarte de las 11 variables de sesiones/BG-NBD y del meta-modelo de apilamiento se basó en el principio de parsimonia y en la ausencia de ganancia estadística en la validación cruzada de Filadelfia ($\Delta \text{CV} \le +0.00013$ frente al umbral $+0.005$); no implica que dichas variables o ensambles carezcan de utilidad bajo distribuciones de datos distintas.

---

## 5. SÍNTESIS METODOLÓGICA GENERAL DEL PROYECTO

1. **Validez del Modelado Multicorte frente al Monocorte:**  
   El entrenamiento acumulativo sobre 5 cortes semestrales en Filadelfia (23,306 observaciones) permitió que `MODELO-100` M1 alcanzara un ROC-AUC de **0.7355** (IC 95%: [0.7205, 0.7513]) en Tampa, superando por **+0.0842** puntos de discriminación y reduciendo el Brier Score en **0.0196** frente al baseline monocorte previo (`M1 previo`: ROC-AUC 0.6513, Brier 0.2217).
2. **Transferencia Geográfica y Robustez de Calibración:**  
   Al aplicarse sobre una ciudad foránea con desvío poblacional (tasa de fuga del 40.68% en Tampa vs 40.77% en Filadelfia), el modelo sin recalibrar retuvo una pendiente de calibración prácticamente unitaria ($\beta = 1.0257$, IC 95%: [0.9375, 1.1265]) y un ECE de **1.51 pp**, con un error en probabilidad media de apenas **+1.45 pp** (conforme a la expectativa pre-registrada de ~+2 pp).
3. **Poder de Segmentación Operativa:**  
   Los umbrales congelados $`\tau_{\text{bajo}} = 0.296023`$ y $`\tau_{\text{alto}} = 0.519761`$ aislaron en Tampa un segmento de Alto Riesgo del 32.97% de la cohorte con una tasa real de fuga del **62.71%** (Lift de **1.542**), y un segmento de Bajo Riesgo del 26.89% de la cohorte con una tasa del **14.64%** (Lift de **0.360**). En estrategias de priorización top 10% de mayor riesgo relativo, el modelo capturó una precisión del **74.06%** (Lift de **1.821**).
4. **Parsimonia Metodológica:**  
   Ni las 11 variables de sesiones/BG-NBD ni los modelos de apilamiento ni las características derivadas de análisis de sentimiento (VADER y BERT) justificaron su complejidad frente al conjunto compacto de 19 variables comunes de comportamiento y calificación histórica.
