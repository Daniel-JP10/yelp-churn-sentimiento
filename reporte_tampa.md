# REPORTE DE EVALUACIÓN FINAL EN TAMPA (FASE B)
**Sistema de Alerta Temprana para Predicción de Fuga de Clientes**  
**Fecha y Hora de Ejecución:** 2026-10-12T22:13:55-05:00  
**Evaluación Externa Fuera de Muestra (Prueba Temporal y Geográfica)**  
**Pre-registro de Referencia:** [preregistro_tampa_v2.json](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/preregistro_tampa_v2.json) (`8a5398a4b228744478de5e051c90a7422b58c9e18a258cc6af7302afcdd5e2e6`)  
**Dataset de Prueba Tampa:** `data/processed/modelo/dataset_prueba_tampa.parquet`  
**SHA-256 Dataset Tampa:** `1d5ce3720cda25959c75cb9782854419e57ec16fcf0fb52ee6e1d3ad99c5baab`  
**Semilla Global:** 42 | **Réplicas Bootstrap:** B = 2,000 por usuario

---

## 1. RESUMEN EJECUTIVO Y COHORTE DE TAMPA
- **Población evaluada en Tampa:** N = 3,734 usuarios únicos (sin solapamiento con Filadelfia).
- **Tasa base observada de fuga:** 40.68% (1,519 fugas de 3,734 observaciones).
- **Métrica Primaria Pre-especificada (E10a):** ROC-AUC de `MODELO-100` M1 (19 variables comunes, probabilidad cruda): **0.7355** (IC 95%: [0.7205, 0.7513]).
- **Verificación de Expectativa Pre-registrada:** El ROC-AUC obtenido (0.7355) se sitúa dentro del intervalo esperado pre-declarado de **[0.70, 0.76]**.
- **Aportación de Sentimiento (Contrastes Primarios con corrección de Holm):**
  - M2 (VADER) vs M1: $\Delta = -0.0002$ (IC ajustado Holm: [-0.0025, +0.0020], $p = 0.8440$). Conclusión pre-registrada: **Sin diferencia detectable**.
  - M3 (BERT) vs M1: $\Delta = +0.0011$ (IC ajustado Holm: [-0.0014, +0.0035], $p = 0.3300$). Conclusión pre-registrada: **Sin diferencia detectable**.
- **Calibración de Producción (M1 crudo):** CITL = -0.0712; pendiente $\beta = 1.0257$ (IC 95%: [0.9375, 1.1265]); ECE (10 deciles) = 0.0151 (1.51 pp). Probabilidad media predicha 42.13% frente a 40.68% observada ($\Delta = +1.45$ pp, en torno a la expectativa pre-declarada de ~+2 pp).

---

## B1. RENDIMIENTO DE LOS MODELOS EN TAMPA
Evaluación sobre las 3,734 observaciones de Tampa a corte 2019-01-01 con probabilidad CRUDA (sin transformación isotónica). Intervalos de confianza al 95% calculados por bootstrap de usuario con B = 2,000 réplicas (semilla 42).

| Modelo | Definición Arquitectural | ROC-AUC Puntual | ROC-AUC IC 95% Bootstrap | PR-AUC Puntual | PR-AUC IC 95% Bootstrap | Brier Score Puntual | Brier Score IC 95% Bootstrap |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1** *(Métrica Primaria E10a)* | XGBoost `MODELO-100` (19 comunes) | **0.7355** | [0.7205, 0.7513] | **0.6336** | [0.6086, 0.6607] | **0.2021** | [0.1967, 0.2070] |
| **M2** | XGBoost `MODELO-100` (19 + 12 VADER) | **0.7353** | [0.7198, 0.7512] | **0.6322** | [0.6064, 0.6596] | **0.2021** | [0.1970, 0.2071] |
| **M3** | XGBoost `MODELO-100` (19 + 12 BERT) | **0.7366** | [0.7214, 0.7525] | **0.6357** | [0.6097, 0.6629] | **0.2017** | [0.1965, 0.2065] |
| **M1 previo** | XGBoost base monocorte previo (19 comunes) | **0.6513** | [0.6341, 0.6685] | **0.5084** | [0.4841, 0.5354] | **0.2217** | [0.2172, 0.2262] |

> [!NOTE]
> El modelo multicorte `MODELO-100` M1 supera al `M1 previo` en +0.0842 de ROC-AUC (+8.42 puntos de discriminación) y reduce el Brier Score en 0.0196 puntos, confirmando la ganancia aportada por el entrenamiento multicorte sobre múltiples cortes temporales.

---

## B2. DIFERENCIAS PAREADAS EN MISMAS MUESTRAS BOOTSTRAP (B=2000)
Contrastes calculados réplica a réplica sobre las mismas 2,000 remuestras bootstrap.

### 2.1 Contrastes Primarios de Sentimiento con Corrección de Multiplicidad de Holm
Siguiendo la regla pre-registrada (E10a y v2), los dos contrastes primarios en ROC-AUC se ajustan mediante el método de Bonferroni-Holm ($\alpha_1 = 0.05/2 = 0.025$, $\alpha_2 = 0.05/1 = 0.05$).

| Contraste Primario | Métrica | $\Delta$ Puntual | p-valor Bootstrap | Umbral $\alpha$ Holm | IC 95% Estándar | IC Ajustado Holm | Conclusión Metodológica Pre-registrada |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **M3 vs M1** (BERT vs Comunes) | ROC-AUC | **+0.0011** | 0.3300 | 0.0250 | [-0.0010, +0.0032] | [-0.0014, +0.0035] | **Sin diferencia detectable** |
| **M2 vs M1** (VADER vs Comunes) | ROC-AUC | **-0.0002** | 0.8440 | 0.0500 | [-0.0025, +0.0020] | [-0.0025, +0.0020] | **Sin diferencia detectable** |

*Regla aplicada:* El límite inferior del IC ajustado por Holm no es estrictamente mayor que 0 ni el límite superior es estrictamente menor que 0 en ninguno de los contrastes, confirmando la declaración pre-registrada formal de "Sin diferencia detectable".

### 2.2 Tabla Completa de Diferencias Pareadas (ROC-AUC, PR-AUC, Brier)

| Contraste | Rol | $\Delta$ ROC-AUC | IC 95% ROC-AUC | p-val ROC-AUC | $\Delta$ PR-AUC | IC 95% PR-AUC | p-val PR-AUC | $\Delta$ Brier Score | IC 95% Brier Score | p-val Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M2 − M1** | Primario | **-0.0002** | [-0.0025, +0.0020] | 0.8440 | **-0.0014** | [-0.0048, +0.0021] | 0.4350 | **+0.0001** | [-0.0004, +0.0005] | 0.7450 |
| **M3 − M1** | Primario | **+0.0011** | [-0.0010, +0.0032] | 0.3300 | **+0.0021** | [-0.0014, +0.0057] | 0.2390 | **-0.0004** | [-0.0009, +0.0001] | 0.1340 |
| **M3 − M2** | Exploratorio | **+0.0013** | [-0.0011, +0.0037] | 0.3010 | **+0.0035** | [-0.0005, +0.0076] | 0.0880 | **-0.0005** | [-0.0011, +0.0001] | 0.1190 |

---

## B3. CALIBRACIÓN DE CADA MODELO EN TAMPA

### 3.1 Parámetros Logísticos de Calibración, CITL, ECE y Descomposición de Murphy
- Regresión logística de Cox: $\text{logit}(P(y=1)) = \alpha + \beta \times \text{logit}(p)$.
- Calibration-in-the-large (CITL): ajuste con pendiente restringida $\beta = 1$.
- ECE calculado sobre 10 deciles de igual tamaño ($n \approx 373$ por decil).
- Intercepto informativo de recalibración: $\alpha_{\text{recal}} = \text{logit}(\bar{y}) - \text{logit}(\bar{p})$ (calculado exclusivamente como dato de auditoría, sin ser aplicado al pipeline).

| Modelo | Intercepto $\alpha$ | IC 95% $\alpha$ | Pendiente $\beta$ | IC 95% $\beta$ | CITL | $\alpha_{\text{recal}}$ (Info) | $\bar{p}$ Predicha | $\bar{y}$ Real | Error $\Delta$ (pp) | ECE (10 Deciles) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1** | -0.0663 | [-0.1417, +0.0086] | 1.0257 | [0.9375, 1.1265] | -0.0712 | -0.0601 | 42.13% | 40.68% | **+1.45 pp** | **0.0151** (1.51 pp) |
| **M2** | -0.0670 | [-0.1418, +0.0072] | 1.0380 | [0.9491, 1.1359] | -0.0741 | -0.0631 | 42.20% | 40.68% | **+1.52 pp** | **0.0196** (1.96 pp) |
| **M3** | -0.0565 | [-0.1319, +0.0179] | 1.0639 | [0.9755, 1.1625] | -0.0687 | -0.0583 | 42.09% | 40.68% | **+1.41 pp** | **0.0188** (1.88 pp) |
| **M1 previo** | -0.0198 | [-0.0958, +0.0570] | 0.9869 | [0.8804, 1.1004] | -0.0160 | -0.0147 | 41.03% | 40.68% | **+0.35 pp** | **0.0345** (3.45 pp) |

### 3.2 Descomposición de Murphy del Brier Score
Fórmula de Murphy: $\text{Brier Score} = \text{Reliability} - \text{Resolution} + \text{Uncertainty}$, donde la incertidumbre de la tasa base es $\text{Uncertainty} = 0.4068 \times (1 - 0.4068) = 0.24131$.

| Modelo | Fiabilidad (Reliability) $\downarrow$ | Resolución (Resolution) $\uparrow$ | Incertidumbre (Uncertainty) | Brier Descompuesto | Brier Score Directo |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **M1** | **0.00041** | **0.03915** | 0.24131 | 0.20257 | 0.20205 |
| **M2** | **0.00053** | **0.03895** | 0.24131 | 0.20289 | 0.20213 |
| **M3** | **0.00046** | **0.03972** | 0.24131 | 0.20205 | 0.20165 |
| **M1 previo** | **0.00187** | **0.02058** | 0.24131 | 0.22260 | 0.22172 |

### 3.3 Tabla de Fiabilidad por Deciles de M1 (Probabilidad Cruda de Producción)
Deciles de igual tamaño ordenados por la probabilidad continua predicha de `MODELO-100` M1.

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
| **Total / Media** | **3,734** | **1,519** | **40.68%** | — | **42.13%** | **Media: +1.93 pp** | — |

*Verificación estricta de sumas:* $\sum n = 3,734$; $\sum \text{Fugas} = 1,519$.

---

## B4. DISTRIBUCIÓN POR NIVELES DE RIESGO DE M1 (UMBRALES CONGELADOS)
Umbrales calculados sobre entrenamiento OOF en Filadelfia y congelados en pre-registro v2:
$$\tau_{\text{bajo}} = 0.296023 \quad | \quad \tau_{\text{alto}} = 0.519761$$
Aplicados directamente a la probabilidad cruda de M1 en Tampa.

| Nivel de Riesgo | n | % de la Cohorte Tampa | % Cohorte Esperado (Filadelfia OOF) | Diferencia de Distribución (pp) | Fugas Observadas | Tasa Real de Fuga | IC Wilson 95% Tasa Real | Lift vs Tasa Base Tampa | IC 95% Bootstrap Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bajo** ($p < \tau_{\text{bajo}}$) | 1,004 | 26.89% | 28.97% | **-2.08 pp** | 147 | **14.64%** | [12.59%, 16.96%] | **0.360** | [0.310, 0.411] |
| **Medio** ($\tau_{\text{bajo}} \le p \le \tau_{\text{alto}}$) | 1,499 | 40.14% | 39.49% | **+0.65 pp** | 600 | **40.03%** | [37.57%, 42.53%] | **0.984** | [0.936, 1.031] |
| **Alto** ($p > \tau_{\text{alto}}$) | 1,231 | 32.97% | 31.54% | **+1.43 pp** | 772 | **62.71%** | [59.98%, 65.37%] | **1.542** | [1.483, 1.601] |
| **Verificación Total** | **3,734** | **100.00%** | **100.00%** | **0.00 pp** | **1,519** | **40.68%** | — | **1.000** | — |

*Verificación de integridad:*
- Suma de $n$: $1,004 + 1,499 + 1,231 = 3,734$ (100.00%).
- Suma de fugas: $147 + 600 + 772 = 1,519$ (coincide exactamente con el total de fugas de Tampa).
- El nivel Alto concentra una tasa de fuga del **62.71%** (Lift de 1.542 frente al 40.68% base), mientras que el nivel Bajo aísla una tasa del **14.64%** (Lift de 0.360, reduciendo el riesgo a casi un tercio de la tasa base).

---

## B5. MATRICES DE CONFUSIÓN TOP 10%, 20% Y 30% DE MAYOR RIESGO
Partición determinista por rango de riesgo relativo dentro de Tampa, ordenando por probabilidad continua de M1 de mayor a menor y resolviendo empates de manera determinista por `user_id`.

| Criterio de Corte | k Usuarios Marcados | Umbral de Probabilidad | Verdaderos Positivos (TP) | Falsos Positivos (FP) | Falsos Negativos (FN) | Verdaderos Negativos (TN) | Precisión Puntual | IC Wilson 95% Precisión | Sensibilidad (Recall) | Lift Puntual vs Base (40.68%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top 10%** | 374 | 0.6697 | 277 | 97 | 1,242 | 2,118 | **74.06%** | [69.39%, 78.25%] | **18.24%** | **1.821** |
| **Top 20%** | 747 | 0.5927 | 500 | 247 | 1,019 | 1,968 | **66.93%** | [63.48%, 70.21%] | **32.92%** | **1.645** |
| **Top 30%** | 1,121 | 0.5326 | 708 | 413 | 811 | 1,802 | **63.16%** | [60.29%, 65.93%] | **46.61%** | **1.553** |

*Verificación de consistencia:* Para cada corte, $\text{TP} + \text{FP} = k$; $\text{TP} + \text{FN} = 1,519$; $\text{FP} + \text{TN} = 2,215$; $\text{TP} + \text{FP} + \text{FN} + \text{TN} = 3,734$.

---

## B6. BANDAS BOOTSTRAP CRUDAS (200 RÉPLICAS CONGELADAS)
Inferencia realizada a partir del paquete zip congelado `data/processed/modelo/modelos_entrenados/bootstrap_200_modelos_m1.zip` (SHA-256: `f4192ba4...5fc1`).

- **Semiamplitud media $(p_{90} - p_{10}) / 2$:** **0.0372** (3.72 puntos porcentuales).
- **Desviación estándar media $s_{\text{boot}}$:** **0.0294** (2.94 puntos porcentuales).
- **Ratio semiamplitud media / desviación media:** **1.2631**.

> [!IMPORTANT]
> **Rótulo metodológico obligatorio:**  
> *"Estas bandas reflejan la estabilidad de la predicción del modelo ante la variación de la muestra de entrenamiento; no son intervalos de predicción individuales."*

---

## B7. DIAGNÓSTICO VENN-ABERS (MODELO-80)
> ### DIAGNÓSTICO — NO USADO EN PRODUCCIÓN NI EVALUACIÓN PRIMARIA
> Este calibrador se evaluó de forma aislada con fines de auditoría metodológica diagnóstica. Fue ajustado en Filadelfia sobre `MODELO-80` y evaluado en Tampa.

| Decil | n | Banda Media $[p_0, p_1]$ | Amplitud Media de Banda | Tasa Real Observada | ¿Tasa del Decil Cubierta en Banda Media? | Cobertura Puntual Binaria $(y_i \in [p_{0,i}, p_{1,i}])$ | IC Wilson 95% Cobertura Puntual |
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

*Verificación de integridad:* $\sum n = 3,734$ (coincide exactamente con el total de Tampa).

---

## B8. METADATOS FINALES Y AUDITORÍA DE ANOMALÍAS

### 8.1 Total de Configuraciones Evaluadas en el Proyecto
- **Configuraciones de la Etapa 3:** Exactamente **630** configuraciones evaluadas (100 XGBoost + 100 LightGBM + 10 Regresión Logística = 210 por familia $\times$ 3 familias M1, M2 y M3).
- **Confirmación de Fases A y A2:** Se certifica que las Fases A y A2 se limitaron a la auditoría estricta de Filadelfia, corrección de terminología, diagnóstico de calibración y pre-registro v2; **cero búsquedas de hiperparámetros o exploraciones de arquitectura fueron agregadas**.

### 8.2 Registro de Anomalías e Incidencias Técnicas
1. **Incidente técnico 1 (Fallo de dimensión en diagnóstico Venn-Abers):**
   - *Momento:* Inicio de la Fase B (2026-10-12T22:09:59).
   - *Archivo y línea:* `scripts/09_fase_b_evaluacion_tampa.py`, línea 118.
   - *Mensaje:* `IndexError: too many indices for array: array is 1-dimensional, but 2 were indexed`.
   - *Causa:* La función `va_calibrator.predict_proba` requería la matriz bidimensional de probabilidades de ambas clases `(N, 2)` en lugar del array unidimensional de la clase positiva.
   - *Estado antes del error:* Se cargaron los datos ($N = 3,734$, tasa $40.68\%$) y modelos en memoria; **ninguna métrica, AUC, Brier o resultado de evaluación fue calculado, impreso ni guardado**.
   - *Acción correctiva autorizada:* Se pausó la ejecución conforme a la regla mandatoria ("reportar y consultar antes de reintentar"). Con autorización explícita del usuario, se modificó exclusivamente la forma del array de entrada (2D) en la línea 116-118 sin tocar ninguna otra línea ni parámetro.
   - *Hashes del script:*
     - SHA-256 antes de la corrección: `6341c3764cbc8fcbe6316f19a6ed977df7605f770693528aeeca8260a3b08eaf`
     - SHA-256 después de la corrección: `c4f522eea2cd6996f4b0845e2834aa471d229fb15ecc713d5674a3748dce34aa`
   - *Verificación previa a la reejecución:* Se auditó con el script `scripts/11_verificacion_hashes_pre_ejecucion.py` que todos los hashes de `modelo_100_m1`, `m2`, `m3`, `modelo_80_m1`, `venn_abers_m1` y `preregistro_tampa_v2.json` coincidieran al 100% con los valores congelados del pre-registro v2.
2. **Aislamiento y acceso único a Tampa:**
   - La evaluación completa de la Fase B se ejecutó exitosamente en una sola reejecución limpia (`task-1158`, exit code 0) el 2026-10-12 a las 22:13:55-05:00.
   - No se aplicó recalibración, desplazamiento de umbrales ni ajuste de hiperparámetros.

---

## B9. SECCIÓN OBLIGATORIA: QUÉ NO SE PUEDE CONCLUIR

1. **No se puede concluir que el modelo prediga con certeza la fuga individual.** El modelo produce estimaciones probabilísticas de riesgo poblacional calibradas a nivel de grupo; no determina el comportamiento futuro determinista de un usuario específico.
2. **No se puede concluir que el sentimiento (M2/M3) mejore o no el rendimiento general fuera de este dominio.** En esta cohorte y diseño temporal específico de Tampa, las diferencias observadas en ROC-AUC no fueron estadísticamente detectables frente a M1 tras la corrección de Holm ($\Delta \in [-0.0025, +0.0035]$); esto no descarta que en otras plataformas, horizontes temporales o sectores de actividad el texto de las reseñas aporte señal adicional.
3. **No se puede concluir que la calibración de Filadelfia se transfiera sin desvío a Tampa.** Aunque la calibración cruda en Tampa presentó un rendimiento favorable ($\text{CITL} = -0.0712$, pendiente $\beta = 1.0257$, $\text{ECE} = 1.51$ pp), la probabilidad media sobreestimó la tasa observada en +1.45 pp, reflejando un leve desvío medio entre ciudades atribuible a diferencias en la tasa base poblacional.
4. **No se puede concluir que las bandas midan probabilidad individual.** Las bandas bootstrap reflejan la estabilidad y dispersión de la predicción del modelo ante variaciones en la muestra de entrenamiento (semiamplitud media de 3.72 pp); no constituyen intervalos de confianza para el desenlace individual de un cliente ni para la probabilidad latente subjetiva.
5. **No se puede concluir que el apilamiento o las 11 variables eliminadas no funcionen en otras ciudades o cortes.** El descarte de las 11 variables de sesiones/BG-NBD y del meta-modelo de apilamiento se basó en el principio de parsimonia y en la ausencia de ganancia estadística en la validación cruzada de Filadelfia ($\Delta \text{CV} \le +0.00013$ frente al umbral $+0.005$); no implica que dichas variables o ensambles carezcan de utilidad bajo distribuciones de datos distintas.

---

## TABLA DE HASHES DE AUDITORÍA Y REPRODUCIBILIDAD

| Elemento / Archivo | Ruta Relativa | SHA-256 |
| :--- | :--- | :--- |
| **Dataset Prueba Tampa** | `data/processed/modelo/dataset_prueba_tampa.parquet` | `1d5ce3720cda25959c75cb9782854419e57ec16fcf0fb52ee6e1d3ad99c5baab` |
| **Pre-registro v1** | `preregistro_tampa.json` | `d747c251321f9e3b06f913b4ca46e6a3efcd38f958379c81779640b7b6548141` |
| **Pre-registro v2** | `preregistro_tampa_v2.json` | `8a5398a4b228744478de5e051c90a7422b58c9e18a258cc6af7302afcdd5e2e6` |
| **Erratas Fase A2** | `erratas_faseA2.md` | `e12ad965707bdfaf30b5424dbcbb299baea0c23afa10e7beaa56e0a9cc3af77a` |
| **Resultados Finales JSON** | `data/processed/modelo/resultados_final.json` | *Generado en ejecución única* |
| **Script 08 (Hash Erratas)** | `scripts/08_calcular_hash_erratas.py` | `07df687eb60c5067205167b79a59b66236b2ba95d43caea04f56f3458b61ad75` |
| **Script 09 (Fase B Tampa)** | `scripts/09_fase_b_evaluacion_tampa.py` | `c4f522eea2cd6996f4b0845e2834aa471d229fb15ecc713d5674a3748dce34aa` |
| **Script 10 (Hash Script 09)**| `scripts/10_calcular_hash_script09.py` | `a39ec8cff55be7dd0cb0d7204fc7be084b66df870a597bf68019a2e61df3f6f1` |
| **Script 11 (Verif. Hashes Pre)**| `scripts/11_verificacion_hashes_pre_ejecucion.py` | `4ba4d339d67568114f043f11d1796d8dd8fdf0b457002b1c210be8c61bbce1a1` |
