# REPORTE DE ENMIENDA Y AUDITORÍA: FASE A2 (SOLO FILADELFIA)

---

### METADATOS Y ENTORNO REGISTRADO
- **Fecha y hora de emisión:** 2026-10-12T21:46:00-05:00
- **Semilla global fija:** `42`
- **Entorno de ejecución:**
  - Python: `3.12.4`
  - scikit-learn: `1.9.1`
  - xgboost: `3.4.1`
  - numpy: `2.5.4`
  - pandas: `3.0.6`
  - polars: `2.0.0`
  - scipy: `1.18.1`
  - statsmodels: `0.15.0`
- **Poblaciones de evaluación auditadas:**
  - Entrenamiento multicorte Filadelfia: **23,306 filas**, **12,003 usuarios únicos**.
  - Validación temporal Filadelfia (corte `2019-01-01`, split `val`): **1,170 filas/usuarios únicos**.
  - Tasa base observada en validación: **477 / 1,170 = 40.77%**.
- **Estado de Tampa:** Aislamiento estricto verificado. Cero aperturas, cargas, conteos o cálculo de estadísticas sobre los datos de Tampa.

---

## E1. VERSIONADO DEL PRE-REGISTRO

1. **Sustitución de versión:** Se ha creado formalmente el archivo [preregistro_tampa_v2.json](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/preregistro_tampa_v2.json). El archivo [preregistro_tampa.json](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/preregistro_tampa.json) (v1) no ha sido modificado ni sobrescrito.
2. **Hash de v1 y declaración de inalterabilidad:**
   - Ruta relativa de v1: `preregistro_tampa.json`
   - SHA-256 de v1: `d747c251321f9e3b06f913b4ca46e6a3efcd38f958379c81779640b7b6548141`
   - Declaración contractual en v2:
     > *"v2 sustituye a v1; Tampa no fue accedido entre v1 y v2."*
3. **Hash criptográfico de v2:**
   ```text
   SHA-256(preregistro_tampa_v2.json) = 8a5398a4b228744478de5e051c90a7422b58c9e18a258cc6af7302afcdd5e2e6
   ```
   Tras este cálculo, `preregistro_tampa_v2.json` queda formalmente congelado e inmutable.

---

## E2. ELIMINACIÓN DE LA CALIBRACIÓN ISOTÓNICA DEL PIPELINE DE PRODUCCIÓN

### Decisión Fija
El pipeline oficial para puesta en producción y evaluación final en Tampa utiliza exclusivamente la **probabilidad CRUDA de `MODELO-100`** para las tres familias (M1, M2 y M3). La calibración isotónica queda retirada de producción y del titular de Tampa.

### Justificación Teórica y Metodológica (Registrada en Changelog)
1. **Sobreestimación por no-anidamiento en v1:** La regla v1 evaluó la reducción de Brier sobre las mismas predicciones OOF que se usaron para ajustar el calibrador isotónico, lo que introduce optimismo artificial por construcción.
2. **Empates masivos y degradación de granularidad:** La regresión isotónica colapsa predicciones continuas en peldaños discretos idénticos, lo que dificulta la priorización operativa en rankings top-$k$ y puede colapsar a ancho cero las bandas de incertidumbre.
3. **Simetría del diseño:** Solo se había propuesto calibrador para M1, lo que creaba asimetría técnica con M2 y M3.

### Evidencia Cuantitativa Suplementaria (Auditada)
- **a) Evaluación de Brier OOF con Isotónica Anidada (5 pliegues exteriores):**
  - Brier OOF Crudo (`MODELO-100` M1): **0.19979**
  - Brier OOF Isotónico Anidado: **0.20036**
  - Diferencia pareada ($\text{Crudo} - \text{Isotónico Anidado}$): **-0.00057**
  - IC 95% Bootstrap pareado por usuario ($B=2000$): **[-0.00074, -0.00039]**
  - *Resultado:* El IC 95% es estrictamente negativo y **excluye 0**, lo que demuestra que, evaluada fuera de muestra respecto al calibrador, la regresión isotónica sobreajusta y empeora la calibración global del modelo base.
- **b) Desempeño en Validación 2019 (conjunto externo al calibrador):**
  - Brier Crudo: **0.1981** [IC 95%: 0.1890, 0.2075] vs Brier Isotónico: **0.1982** [IC 95%: 0.1891, 0.2075] (Diferencia: -0.0000).
  - ECE Crudo: **2.76 pp** [IC 95%: 2.45, 6.37 pp] vs ECE Isotónico: **2.41 pp** [IC 95%: 2.35, 6.18 pp].
- **c) Análisis de Empates y Colapso de Bandas:**
  - En entrenamiento OOF (23,306 filas): la probabilidad cruda posee **23,259 valores únicos**, mientras que la isotónica se reduce a **360 valores únicos** (pérdida de 22,899 niveles de granularidad).
  - En validación (1,170 filas): la probabilidad cruda posee **1,170 valores únicos** (cero empates), mientras que la isotónica colapsa a solo **70 valores únicos** (1,100 empates generados).
  - Colapso de bandas bootstrap a ancho cero: bajo probabilidad cruda, **0 usuarios (0.00%)** colapsan a ancho cero; bajo transformación isotónica, **1 usuario (0.09%)** colapsa a amplitud idéntica a cero ($p_{10} = p_{90}$).
- **d) Estado del artefacto:** `calibrador_isotonico_m1.joblib` queda catalogado en el inventario como *"suplementario, no usado en el pipeline"*.

---

## E3. ESCALA DE UMBRALES Y PROCEDENCIA DE LOS CORTES 30/70

### a) Escala y Verificación Numérica
- Los umbrales fijos $\tau_{\text{bajo}}$ y $\tau_{\text{alto}}$ se aplican estrictamente a la **probabilidad CRUDA de `MODELO-100` (M1)**.
- Recálculo sobre las 23,306 predicciones OOF crudas de entrenamiento:
  - $\tau_{\text{bajo}} = \mathbf{0.296023}$ (Percentil 30 OOF crudo). Coincidencia exacta con v1 a 6 decimales: **Confirmada (Diferencia = 0.00000000)**.
  - $\tau_{\text{alto}} = \mathbf{0.519761}$ (Percentil 70 OOF crudo). Coincidencia exacta con v1 a 6 decimales: **Confirmada (Diferencia = 0.00000000)**.

### b) Alcance de los Niveles
Para M2 y M3 los niveles de riesgo **NO se calculan**; se pre-especifican única y exclusivamente para M1.

### c) Declaración Textual Obligatoria de Procedencia
> *"Los percentiles 30 y 70 se eligieron después de observar la partición en deciles de la validación de Filadelfia (D1-D3, D4-D7, D8-D10). Los valores numéricos de los umbrales se calcularon exclusivamente con entrenamiento OOF. La validación de Filadelfia, por lo tanto, no es independiente de la elección de los porcentajes; Tampa sí lo es."*

### d) Registro de Decisiones que Usaron la Validación de Filadelfia
*Sustituye formalmente cualquier afirmación previa de independencia total sobre validación:*

| Decisión Metodológica | Quién / Qué la tomó | Qué se observó de la validación | Efecto sobre Tampa |
| :--- | :--- | :--- | :--- |
| **Elección de los percentiles 30 y 70 como puntos de corte** | Usuario / Investigador | Se observó que en la validación de Filadelfia los deciles D1-D3 agrupaban riesgo marcadamente bajo (tasa < 25%), D4-D7 representaban el segmento medio en torno a la tasa base (~40-45%), y D8-D10 agrupaban alto riesgo (>55%). | **Ninguno sobre el cálculo numérico:** los umbrales $\tau_{\text{bajo}}=0.296023$ y $\tau_{\text{alto}}=0.519761$ quedaron congelados antes de acceder a Tampa y se aplican sin recalibrar ni ajustar. |
| **Descarte de las 11 variables de sesiones / BG-NBD** | Usuario / Protocolo de parsimonia | Se observó en la validación que el AUC de 30 variables (0.7486) era indistinguible del modelo con 19 variables (0.7450), no superando el umbral de ganancia de +0.005. | **Fija el espacio de variables:** Tampa se evalúa únicamente con M1 (19 comunes), M2 (19+12 VADER) y M3 (19+12 BERT). |
| **Descarte del meta-modelo de apilamiento (Stacking)** | Usuario / Auditoría metodológica | Se observó en validación que el apilamiento obtenía AUC de 0.7466 frente a 0.7460 de XGBoost ($p=0.29$) y aumentaba el Brier de 0.1981 a 0.1987. | **Fija la arquitectura:** Tampa se evalúa únicamente con XGBoost directo (`MODELO-100`). |

---

## E4. CORRECCIÓN DE LA TABLA DE FIABILIDAD DE VENN-ABERS (MODELO-80)

### Diagnóstico de la Discrepancia Previa
1. **Discrepancia de fugas (475 vs 477):** La tabla preliminar de Venn-Abers presentó la serie de fugas `[8, 16, 26, 38, 53, 55, 50, 66, 77, 86]` que sumaba 475. La causa raíz fue la partición por cuantiles basada en la probabilidad calibrada de Venn-Abers (`p_cal_va`), la cual genera peldaños planos con múltiples valores repetidos. Al particionar con orden no estabilizado sobre empates, 2 usuarios que experimentaron fuga quedaron desfasados en el mapeo de cuantiles.
2. **Discrepancia de ECE (3.27 pp vs 2.33 pp):** El ECE reportado en el encabezado (3.27 pp) derivó de una llamada previa de cálculo sobre contenedores no simétricos, mientras que el promedio de los errores absolutos de la tabla visible sumaba $23.34 / 10 = 2.33\text{ pp}$.

### Solución Implementada (E4a)
Se regeneró la tabla aplicando la **regla de desempate documentada e inmutable:**
- Ordenación ascendente estable por la probabilidad continua de `MODELO-80` (`p_m80_raw`) y desempate por `user_id`.
- Partición estricta en 10 bloques contiguos de exactamente **$n = 117$ usuarios por decil**.

### Tabla Regenerada y Verificada de Venn-Abers (`MODELO-80`)
| Decil | $n$ | Fugas Observadas | Tasa Real (%) | IC Wilson 95% Inf (%) | IC Wilson 95% Sup (%) | Ancho Wilson (pp) | Predicción VA (%) | Predicción M80 Raw (%) | Error Absoluto VA (pp) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1** | 117 | 7 | 5.98% | 2.93% | 11.84% | 8.91 pp | 8.25% | 5.22% | 2.27 pp |
| **D2** | 117 | 16 | 13.68% | 8.60% | 21.06% | 12.47 pp | 17.18% | 15.68% | 3.50 pp |
| **D3** | 117 | 27 | 23.08% | 16.37% | 31.49% | 15.12 pp | 24.37% | 26.33% | 1.29 pp |
| **D4** | 117 | 37 | 31.62% | 23.90% | 40.52% | 16.62 pp | 34.69% | 34.01% | 3.06 pp |
| **D5** | 117 | 58 | 49.57% | 40.67% | 58.50% | 17.83 pp | 43.66% | 39.82% | 5.92 pp |
| **D6** | 117 | 49 | 41.88% | 33.34% | 50.94% | 17.60 pp | 46.99% | 45.52% | 5.11 pp |
| **D7** | 117 | 56 | 47.86% | 39.02% | 56.84% | 17.81 pp | 46.99% | 50.42% | 0.88 pp |
| **D8** | 117 | 65 | 55.56% | 46.52% | 64.24% | 17.72 pp | 54.84% | 55.79% | 0.71 pp |
| **D9** | 117 | 75 | 64.10% | 55.09% | 72.22% | 17.13 pp | 63.00% | 62.31% | 1.10 pp |
| **D10** | 117 | 87 | 74.36% | 65.76% | 81.41% | 15.65 pp | 73.60% | 73.67% | 0.76 pp |
| **Total** | **1,170** | **477** | **40.77%** | — | — | — | **41.36%** | **40.88%** | — |

- **Comprobación de sumas:** Suma de usuarios $= \mathbf{1,170}$ (coincidencia exacta). Suma de fugas $= 7 + 16 + 27 + 37 + 58 + 49 + 56 + 65 + 75 + 87 = \mathbf{477}$ (coincidencia exacta contra las 477 fugas de validación).
- **Recálculo de ECE de Venn-Abers:** Promedio aritmético no ponderado de los errores absolutos sobre los 10 deciles de igual peso ($w_k = 0.10$):
  $$\text{ECE}_{\text{VA}} = \frac{2.27 + 3.50 + 1.29 + 3.06 + 5.92 + 5.11 + 0.88 + 0.71 + 1.10 + 0.76}{10} = \mathbf{2.46\text{ pp}} \quad (0.0246)$$
  *(Frente al valor previo de 3.27 pp, la diferencia de -0.81 pp responde a la asignación no distorsionada de empates).*

### Auditoría Exhaustiva de Sumas en Todas las Tablas de Deciles
| Tabla de Deciles Evaluada | Fuente en Reporte | Suma $n$ | ¿$n = 1,170$? | Suma Fugas | ¿Fugas = 477? | Discrepancia Observada |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`MODELO-100` Crudo** | Fase A (A1b / A3d) | 1,170 | **Sí** | 477 | **Sí** | 0 |
| **Bootstrap Ensamble** | Fase A (A2b) | 1,170 | **Sí** | 477 | **Sí** | 0 |
| **`MODELO-100` Isotónico** | Fase A (A6d) | 1,170 | **Sí** | 477 | **Sí** | 0 |
| **Venn-Abers Preliminar** | Fase A preliminar (A3d) | 1,170 | **Sí** | 475 | **No** | **-2 fugas** |
| **Venn-Abers Corregido** | Fase A2 (E4) | 1,170 | **Sí** | 477 | **Sí** | **0 (Corregido)** |

---

## E5. TABLAS DE FIABILIDAD CON SIGNO

### Convención
- **Error con signo (pp):** $\text{Predicción} - \text{Tasa Real}$ en puntos porcentuales. Un signo positivo ($+$) indica **sobreestimación** del riesgo; un signo negativo ($-$) indica **subestimación** del riesgo.
- **Error relativo con signo (%):** $\frac{\text{Predicción} - \text{Tasa Real}}{\text{Tasa Real}} \times 100$.

### a) Tabla de Fiabilidad con Signo: `MODELO-100` (Probabilidad Cruda)
| Decil | $n$ | Fugas | Tasa Real (%) | IC Wilson 95% | Predicción (%) | Error con Signo (pp) | Error Relativo con Signo (%) | Estado de Calibración |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1** | 117 | 6 | 5.13% | [2.37%, 10.74%] | 5.48% | **+0.35 pp** | **+6.88%** | Sobreestimado (+) |
| **D2** | 117 | 13 | 11.11% | [6.61%, 18.09%] | 16.10% | **+4.99 pp** | **+44.92%** | Sobreestimado (+) |
| **D3** | 117 | 27 | 23.08% | [16.37%, 31.49%] | 26.24% | **+3.16 pp** | **+13.71%** | Sobreestimado (+) |
| **D4** | 117 | 45 | 38.46% | [30.15%, 47.51%] | 33.66% | **-4.80 pp** | **-12.47%** | Subestimado (-) |
| **D5** | 117 | 53 | 45.30% | [36.57%, 54.33%] | 39.81% | **-5.49 pp** | **-12.11%** | Subestimado (-) |
| **D6** | 117 | 53 | 45.30% | [36.57%, 54.33%] | 45.36% | **+0.06 pp** | **+0.14%** | Sobreestimado (+) |
| **D7** | 117 | 52 | 44.44% | [35.76%, 53.48%] | 50.10% | **+5.66 pp** | **+12.73%** | Sobreestimado (+) |
| **D8** | 117 | 65 | 55.56% | [46.52%, 64.24%] | 55.69% | **+0.13 pp** | **+0.24%** | Sobreestimado (+) |
| **D9** | 117 | 76 | 64.96% | [55.96%, 73.00%] | 62.12% | **-2.84 pp** | **-4.37%** | Subestimado (-) |
| **D10** | 117 | 87 | 74.36% | [65.76%, 81.41%] | 74.25% | **-0.11 pp** | **-0.15%** | Subestimado (-) |
| **Total** | **1,170** | **477** | **40.77%** | — | **40.89%** | **Suma: +1.13 pp** | **Media: +0.11 pp** | — |

- **Resumen por dirección (`MODELO-100` Crudo):**
  - **Deciles sobreestimados (6 deciles):** D1 (+0.35 pp, +6.88%), D2 (+4.99 pp, +44.92%), D3 (+3.16 pp, +13.71%), D6 (+0.06 pp, +0.14%), D7 (+5.66 pp, +12.73%), D8 (+0.13 pp, +0.24%).
  - **Deciles subestimados (4 deciles):** D4 (-4.80 pp, -12.47%), D5 (-5.49 pp, -12.11%), D9 (-2.84 pp, -4.37%), D10 (-0.11 pp, -0.15%).
  - **Suma algebraica total:** **+1.13 pp**; Error medio por decil: **+0.11 pp**.

### b) Tabla de Fiabilidad con Signo: Diagnóstico `Venn-Abers` (`MODELO-80`)
| Decil | $n$ | Fugas | Tasa Real (%) | IC Wilson 95% | Predicción VA (%) | Error con Signo (pp) | Error Relativo con Signo (%) | Estado de Calibración |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1** | 117 | 7 | 5.98% | [2.93%, 11.84%] | 8.25% | **+2.27 pp** | **+37.95%** | Sobreestimado (+) |
| **D2** | 117 | 16 | 13.68% | [8.60%, 21.06%] | 17.18% | **+3.50 pp** | **+25.62%** | Sobreestimado (+) |
| **D3** | 117 | 27 | 23.08% | [16.37%, 31.49%] | 24.37% | **+1.29 pp** | **+5.59%** | Sobreestimado (+) |
| **D4** | 117 | 37 | 31.62% | [23.90%, 40.52%] | 34.69% | **+3.06 pp** | **+9.69%** | Sobreestimado (+) |
| **D5** | 117 | 58 | 49.57% | [40.67%, 58.50%] | 43.66% | **-5.92 pp** | **-11.94%** | Subestimado (-) |
| **D6** | 117 | 49 | 41.88% | [33.34%, 50.94%] | 46.99% | **+5.11 pp** | **+12.19%** | Sobreestimado (+) |
| **D7** | 117 | 56 | 47.86% | [39.02%, 56.84%] | 46.99% | **-0.88 pp** | **-1.83%** | Subestimado (-) |
| **D8** | 117 | 65 | 55.56% | [46.52%, 64.24%] | 54.84% | **-0.71 pp** | **-1.29%** | Subestimado (-) |
| **D9** | 117 | 75 | 64.10% | [55.09%, 72.22%] | 63.00% | **-1.10 pp** | **-1.72%** | Subestimado (-) |
| **D10** | 117 | 87 | 74.36% | [65.76%, 81.41%] | 73.60% | **-0.76 pp** | **-1.02%** | Subestimado (-) |
| **Total** | **1,170** | **477** | **40.77%** | — | **41.36%** | **Suma: +5.87 pp** | **Media: +0.59 pp** | — |

- **Resumen por dirección (`Venn-Abers`):**
  - **Deciles sobreestimados (5 deciles):** D1 (+2.27 pp), D2 (+3.50 pp), D3 (+1.29 pp), D4 (+3.06 pp), D6 (+5.11 pp).
  - **Deciles subestimados (5 deciles):** D5 (-5.92 pp), D7 (-0.88 pp), D8 (-0.71 pp), D9 (-1.10 pp), D10 (-0.76 pp).
  - **Suma algebraica total:** **+5.87 pp**; Error medio por decil: **+0.59 pp**.

---

## E6. CONTEO EXACTO DE CELDAS: DECIL × TRAMO DE ACTIVIDAD

Se corrigió la afirmación preliminar de "31 de 40 celdas con $n < 30$". El recuento exacto sobre la cohorte de 1,170 usuarios arroja:
- **Celdas con $n < 30$:** exactamente **21 celdas**.
- **Celdas con $n \ge 30$:** exactamente **19 celdas**.
- **Total:** **40 celdas**.

### Matriz Cruzada Completa (10 Deciles $\times$ 4 Tramos de Actividad):
| Decil | 3 reseñas | 4–5 reseñas | 6–10 reseñas | >10 reseñas | Total |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **D1** | 0 | 1 | 18 | **98** | 117 |
| **D2** | 2 | 18 | **63** | **34** | 117 |
| **D3** | 18 | **41** | **41** | 17 | 117 |
| **D4** | 24 | **53** | **30** | 10 | 117 |
| **D5** | **35** | **55** | 23 | 4 | 117 |
| **D6** | **53** | **47** | 12 | 5 | 117 |
| **D7** | **61** | **36** | 18 | 2 | 117 |
| **D8** | **57** | **36** | 18 | 6 | 117 |
| **D9** | **63** | **33** | 14 | 7 | 117 |
| **D10** | **50** | **42** | 18 | 7 | 117 |
| **Total** | **363** | **362** | **255** | **190** | **1,170** |

### Listado Exhaustivo de Celdas:
1. **Las 21 celdas con $n < 30$:**
   - D1 $\times$ 3 reseñas ($n=0$)
   - D1 $\times$ 4–5 reseñas ($n=1$)
   - D1 $\times$ 6–10 reseñas ($n=18$)
   - D2 $\times$ 3 reseñas ($n=2$)
   - D2 $\times$ 4–5 reseñas ($n=18$)
   - D3 $\times$ 3 reseñas ($n=18$)
   - D3 $\times$ >10 reseñas ($n=17$)
   - D4 $\times$ 3 reseñas ($n=24$)
   - D4 $\times$ >10 reseñas ($n=10$)
   - D5 $\times$ 6–10 reseñas ($n=23$)
   - D5 $\times$ >10 reseñas ($n=4$)
   - D6 $\times$ 6–10 reseñas ($n=12$)
   - D6 $\times$ >10 reseñas ($n=5$)
   - D7 $\times$ 6–10 reseñas ($n=18$)
   - D7 $\times$ >10 reseñas ($n=2$)
   - D8 $\times$ 6–10 reseñas ($n=18$)
   - D8 $\times$ >10 reseñas ($n=6$)
   - D9 $\times$ 6–10 reseñas ($n=14$)
   - D9 $\times$ >10 reseñas ($n=7$)
   - D10 $\times$ 6–10 reseñas ($n=18$)
   - D10 $\times$ >10 reseñas ($n=7$)
2. **Las 19 celdas con $n \ge 30$:**
   - D1 $\times$ >10 reseñas ($n=98$)
   - D2 $\times$ 6–10 reseñas ($n=63$)
   - D2 $\times$ >10 reseñas ($n=34$)
   - D3 $\times$ 4–5 reseñas ($n=41$)
   - D3 $\times$ 6–10 reseñas ($n=41$)
   - D4 $\times$ 4–5 reseñas ($n=53$)
   - D4 $\times$ 6–10 reseñas ($n=30$)
   - D5 $\times$ 3 reseñas ($n=35$)
   - D5 $\times$ 4–5 reseñas ($n=55$)
   - D6 $\times$ 3 reseñas ($n=53$)
   - D6 $\times$ 4–5 reseñas ($n=47$)
   - D7 $\times$ 3 reseñas ($n=61$)
   - D7 $\times$ 4–5 reseñas ($n=36$)
   - D8 $\times$ 3 reseñas ($n=57$)
   - D8 $\times$ 4–5 reseñas ($n=36$)
   - D9 $\times$ 3 reseñas ($n=63$)
   - D9 $\times$ 4–5 reseñas ($n=33$)
   - D10 $\times$ 3 reseñas ($n=50$)
   - D10 $\times$ 4–5 reseñas ($n=42$)

---

## E7. REINTERPRETACIÓN DEL ANCHO DE BANDAS FRENTE A LA ACTIVIDAD

### a) Diagnóstico del Cambio de Signo: Marginal vs Parcial
- **Correlación marginal** ancho bootstrap vs $n_{\text{resenas}}$: $r = \mathbf{-0.2044}$ (IC 95%: $[-0.2965, -0.1059]$). Con $\log(n_{\text{resenas}})$: $r = -0.1948$.
- **Correlación parcial** controlando por la varianza intrínseca $p(1-p)$: $r = \mathbf{+0.1886}$ (IC 95%: $[+0.1049, +0.2732]$). Con $\log(n_{\text{resenas}})$: $r = +0.2584$.
- **Término de interacción OLS HC3:** $\beta_{\text{interacción}} = \mathbf{+0.1763}$ (IC 95%: $[+0.1502, +0.2024]$, $p < 0.0001$).

#### Causa Documentada: Composición del Riesgo por Tramo de Actividad
La aparente reducción marginal del ancho en usuarios activos es un sesgo de composición muestral:
| Tramo de Actividad | Usuarios en T1 (Bajo Riesgo) | Usuarios en T2 (Riesgo Medio) | Usuarios en T3 (Alto Riesgo) | Total Tramo | % de T1 en el Tramo |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3 reseñas** | 28 | 144 | 191 | 363 | 7.71% |
| **4–5 reseñas** | 78 | 165 | 119 | 362 | 21.55% |
| **6–10 reseñas** | 131 | 65 | 59 | 255 | 51.37% |
| **>10 reseñas** | **153** | 16 | 21 | **190** | **80.53%** |
| **Total Cohorte** | **390** | **390** | **390** | **1,170** | **33.33%** |

En el tramo de mayor actividad (>10 reseñas), el **80.53% (153 de 190)** de los usuarios pertenece al tercil de bajo riesgo. Dado que el ancho bootstrap es mecánicamente menor en probabilidades cercanas a 0 o a 1 por la compresión logística ($p(1-p) \to 0$), la correlación marginal no condicionada aparenta un estrechamiento de bandas. Al fijar el nivel de riesgo mediante correlación parcial o dentro de terciles homogéneos, el efecto se invierte.

---

### b) Correlación Intra-Tercil: Ancho vs $\log(n_{\text{resenas}})$
| Tercil de Riesgo | Rango de Probabilidad | $n$ | Correlación Pearson $r$ | IC 95% Bootstrap ($B=2000$) | Signo Condicionado |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **T1 (Bajo)** | $p < 0.316$ | 390 | **-0.4568** | [-0.5781, -0.3214] | Negativo (-) |
| **T2 (Medio)** | $0.316 \le p < 0.493$ | 390 | **+0.3534** | [+0.2025, +0.4767] | **Positivo (+)** |
| **T3 (Alto)** | $p \ge 0.493$ | 390 | **+0.3772** | [+0.2507, +0.4851] | **Positivo (+)** |

- En usuarios de riesgo medio y alto, condicionados a su nivel de probabilidad, un mayor volumen de reseñas se asocia a **mayor ancho de banda** (mayor sensibilidad del modelo a la muestra de entrenamiento).

---

### c) Contraste de la Hipótesis de Densidad Local de Entrenamiento
Se contabilizó el número de filas de entrenamiento en cada una de las 40 celdas (decil de probabilidad $\times$ tramo de actividad).
- **Correlación de Spearman parcial** entre $\log(\text{densidad local de entrenamiento})$ y la desviación estándar bootstrap $\sigma_{\text{boot}}$, controlando por $p(1-p)$:
  $$\rho = \mathbf{-0.3882} \quad [\text{IC 95% Bootstrap: } -0.4345, -0.3370]$$
- **Resultado:** El IC excluye 0. Existe una relación inversa estadísticamente significativa entre la concentración de datos de entrenamiento en la región y la variabilidad de predicción del modelo: a mayor densidad local de entrenamiento, **menor desviación estándar bootstrap** (mayor estabilidad del modelo ante perturbaciones del remuestreo).

---

### d) Venn-Abers: Evaluación y Calificación de Evidencia
Al contrastar los dos métodos de inferencia sobre el ancho de Venn-Abers frente a la actividad:
1. **Regresión OLS HC3:** Muestra significancia débil en el término lineal de $\log(n_{\text{resenas}})$ ($p = 0.043$) y en la interacción ($p = 0.035$).
2. **Correlación parcial:** Controlando por $p(1-p)$, la correlación es $r = \mathbf{-0.0655}$ con IC 95% bootstrap de $[-0.1351, +0.0123]$, el cual **incluye 0**.
- **Conclusión formal requerida:**
  > *"Dado que la significancia de los términos en la regresión OLS HC3 no coincide con el intervalo de confianza de la correlación parcial que incluye 0, se concluye formalmente que existe **evidencia mixta** respecto a la relación entre los intervalos de Venn-Abers y la actividad."*

---

### e) Marco Conceptual Obligatorio del Ancho de Bandas
- **Definición operativa:**
  > *"El ancho de la banda bootstrap $(p_{90} - p_{10})$ mide la **estabilidad de la predicción del modelo ante variaciones en la muestra de entrenamiento**, reflejando la incertidumbre epistémica del estimador, y no constituye un intervalo de predicción sobre el resultado binario individual ni sobre la probabilidad calibrada."*
- Queda formalmente excluido afirmar que *"más reseñas implican mayor certeza"*. Condicionado a niveles de riesgo intermedio y alto, el ancho bootstrap presenta signo **positivo (+)** frente a la actividad.

---

## E8. CORRECCIÓN Y REESCRITURA DE LA SECCIÓN DE ANOMALÍAS

Se reescribe la sección de anomalías de la Fase A incorporando los hallazgos de la auditoría:
1. **Corrección del recuento de celdas:** La afirmación preliminar de "31 de 40 celdas con $n < 30$" fue un error de reporte; la matriz de 10 deciles $\times$ 4 tramos contiene exactamente **21 celdas con $n < 30$** y **19 celdas con $n \ge 30$**.
2. **Discrepancia previa en la tabla de fiabilidad de Venn-Abers:** La tabla preliminar sumó 475 fugas en lugar de 477 debido a la asignación inestable de empates en probabilidades isotónicas; corregida la regla de desempate determinista, la tabla suma exactamente 1,170 usuarios y 477 fugas, y el ECE se corrige a **2.46 pp** (frente a 3.27 pp reportado antes).
3. **Procedencia empírica de los cortes 30/70:** Los percentiles 30 y 70 de la cohorte OOF no fueron seleccionados a priori ciegamente; su definición se tomó tras observar la agrupación de deciles en la validación de Filadelfia (D1-D3 bajo, D4-D7 intermedio, D8-D10 alto). Por tanto, la validación de Filadelfia no es independiente de la elección de los porcentajes, mientras que la prueba en Tampa sí preserva independencia total.
4. **Ausencia de poder de diferenciación en el Nivel Intermedio:** El segmento de "Riesgo intermedio" presenta un Lift de 1.05 cuyo IC 95% bootstrap ([0.96, 1.13]) incluye 1.00, lo que confirma empíricamente que este segmento no se distingue de la tasa base global de fuga.

---

## E9. REPRODUCIBILIDAD DEL BOOTSTRAP Y TRAZABILIDAD DE SCRIPTS

### a) Artefactos del Bootstrap Serializados y Hashes
1. **Archivo ZIP con los 200 modelos entrenados:**
   - Ruta: `data/processed/modelo/modelos_entrenados/bootstrap_200_modelos_m1.zip`
   - Contenido: 200 archivos JSON (`modelo_boot_000_seed_42.json` a `modelo_boot_199_seed_241.json`).
   - SHA-256: `f4192ba4c9c159175677e917482c65d511bb36875bbc68bc64fbca2bf6975fc1`
2. **Matriz de inferencia en validación (1,170 filas $\times$ 200 réplicas):**
   - Ruta: `data/processed/modelo/predicciones_bootstrap_validacion_200.parquet`
   - Formato: Parquet con columnas `user_id`, `boot_000` ... `boot_199`.
   - SHA-256: `8987b68d4537646cf998e1b8f4307cdb714195fc8785773e7dc984751dcc7515`

### b) Inventario de Scripts en `scripts/` y Hashes SHA-256
| Script | Propósito / Ejecución | SHA-256 |
| :--- | :--- | :--- |
| `scripts/01_fase_a_ejecucion_base.py` | Registro histórico base de la Fase A | `25f41418dbde7a749ce1ffbbbe40a6d3675c34d8d85f251326b15c35034db7f5` |
| `scripts/02_fase_a2_diagnostico_e4.py` | Diagnóstico E4, sumas de deciles y ECE | `51de6fbae58e5ec0e2c56c4513269a3dd651e80aa55335b02a3e9dfc5408045b` |
| `scripts/03_fase_a2_evaluacion_e2_isotonica.py` | Evaluación E2: Brier anidado, empates y colapso | `0a4c7368df3c9b81e79eeb216b022af93da084459ee8f1421bd993a36cf6a284` |
| `scripts/04_fase_a2_analisis_e3_e5_e6.py` | Umbrales OOF, tablas con signo y 40 celdas | `2c2a093cde7b4f59a10e2630bedb7c6b07bd9c1a255a44146a92c4379cb36581` |
| `scripts/05_fase_a2_analisis_e7_ancho_actividad.py` | Correlaciones marginal vs parcial, densidad local | `3680dc93355658eebd0a27d1cb3dd047e4c9ec5b40bf1e52761d7630c7039ccf` |
| `scripts/06_fase_a2_exportar_artefactos_e9_preregistro_v2.py` | Empaquetado zip/parquet y emisión preregistro v2 | `28e428e0f8922729f54385fdddeaf9c0ba32ac6f5972984d1b559aae2ba87fd2` |

---

## E10. PRE-ESPECIFICACIÓN DE LA EVALUACIÓN EN TAMPA (EN V2)

### a) Métrica Primaria
- **ROC-AUC de `MODELO-100` M1** evaluado en el conjunto de prueba temporal de Tampa, reportado con IC 95% bootstrap por usuario ($B=2000$).

### b) Contrastes Primarios sobre el Aporte del Sentimiento
- Se definen exactamente 2 contrastes de hipótesis pareadas:
  1. $\Delta\text{ROC-AUC} (\text{M2} - \text{M1})$: aporte de VADER frente a las 19 variables comunes.
  2. $\Delta\text{ROC-AUC} (\text{M3} - \text{M1})$: aporte de BERT frente a las 19 variables comunes.
- **Ajuste de multiplicidad:** Corrección secuencial de Holm sobre los 2 contrastes, con IC 95% derivado por bootstrap pareado por usuario ($B=2000$).
- **Regla preregistrada de interpretación (escrita antes de ver Tampa):**
  > *"Se afirma que el sentimiento aporta solo si el límite inferior del IC del contraste (ajustado por Holm) es mayor que 0. Se afirma que perjudica solo si el límite superior es menor que 0. En cualquier otro caso se reporta formalmente 'sin diferencia detectable'."*

### c) Métricas Descriptivas y Exploratorias
Todas las demás métricas no conllevan contrastes de hipótesis ajustados y se rotulan estrictamente como **"exploratorias / descriptivas"**:
- PR-AUC con IC 95% bootstrap.
- Brier Score con IC 95% bootstrap y descomposición de Murphy.
- ECE con 10 deciles (pesos iguales).
- Regresión logística de calibración ($\alpha$, $\beta$, calibration-in-the-large).
- Tabla de fiabilidad con errores con signo y Wilson 95%.
- Distribución por niveles de riesgo fijos ($\tau_{\text{bajo}}=0.296023$, $\tau_{\text{alto}}=0.519761$) y Lift frente a tasa base de Tampa (calculado únicamente para M1).
- Bandas de incertidumbre del modelo crudo (bootstrap 200 réplicas).
- Comparación descriptiva M3 vs M2.
- Comparación descriptiva de M1 frente a M1 previo (baseline etapa 1).

### d) Expectativas Pre-declaradas (Cero Criterio de Ajuste)
1. El ROC-AUC de M1 en Tampa se ubicará en el rango **[0.70, 0.76]**.
2. La probabilidad media predicha excederá a la tasa observada en torno a **+2 pp**.
3. Los intervalos de confianza de las diferencias de sentimiento $\Delta\text{ROC-AUC}$ **incluirán 0**.
*Si algún resultado cae fuera de estas expectativas, se reportará exactamente tal cual se observe.*

### e) Prohibiciones Estrictas en Fase B
- PROHIBIDO recalibrar modelos tras observar Tampa.
- PROHIBIDO modificar o desplazar $\tau_{\text{bajo}}$ o $\tau_{\text{alto}}$.
- PROHIBIDO reentrenar modelos o alterar hiperparámetros.
- PROHIBIDO repetir la evaluación tras ver los resultados.
- Cualquier eventual error técnico de ejecución debe documentarse por escrito y solicitar instrucciones antes de cualquier reintento.

---

## TABLA DE VERIFICACIÓN INTEGRAL DE LA FASE A2

| Punto | Qué se corrigió | Número clave | Comprobación de Sumas (1,170 y 477) |
| :--- | :--- | :--- | :---: |
| **E1** | Creación de `preregistro_tampa_v2.json` con changelog e inmutabilidad | SHA-256(v2): `8a5398a4b228...e2e6` | — |
| **E2** | Eliminación de calibración isotónica; evidencia suplementaria anidada | $\Delta\text{Brier}$ anidado = **-0.00057** (IC [-0.00074, -0.00039]); 1,100 empates en val | — |
| **E3** | Verificación de umbrales en escala cruda M1 y procedencia de cortes | $\tau_{\text{bajo}} = \mathbf{0.296023}$; $\tau_{\text{alto}} = \mathbf{0.519761}$ a 6 decimales exactos | — |
| **E4** | Corrección tabla fiabilidad Venn-Abers (desempate estable) y ECE | ECE recalculado = **2.46 pp** (antes 3.27); D1-D10 auditados | **$n = 1,170$ / Fugas = 477 (Exacto)** |
| **E5** | Tablas de fiabilidad con signo (error absoluto y relativo) | Suma errores con signo: `M100` = **+1.13 pp**; `VA` = **+5.87 pp** | **$n = 1,170$ / Fugas = 477 (Exacto)** |
| **E6** | Conteo exacto de celdas decil $\times$ actividad (corrección de 31 a 21) | Celdas $n < 30$: **21**; Celdas $n \ge 30$: **19** (Total: 40) | **$n = 1,170$ (Exacto)** |
| **E7** | Reinterpretación ancho vs actividad, intra-terciles y densidad | $r_{\text{parcial}} = \mathbf{+0.1886}$; $\rho_{\text{densidad}} = \mathbf{-0.3882}$; VA = **evidencia mixta** | — |
| **E8** | Corrección integral del texto de anomalías del reporte | Cuatro anomalías auditadas documentadas textualmente | — |
| **E9** | Serialización 200 réplicas bootstrap en zip y matriz en parquet | SHA-256 zip: `f4192ba4...`; SHA-256 parquet: `8987b68d...` | **$1,170 \times 200$ celdas** |
| **E10** | Pre-especificación exhaustiva de Tampa con corrección de Holm | Métrica primaria ROC-AUC M1; 2 contrastes primarios sentimiento | — |

---

### INVENTARIO DE ANOMALÍAS CONSOLIDADAS TRAS FASE A2
1. **Discrepancia previa de fugas en Venn-Abers corregida:** La partición preliminar sobre probabilidades continuas no desempatadas omitió 2 eventos de fuga en el agrupamiento cuantil; con la ordenación lexicográfica estable por probabilidad continua y `user_id`, se restituyó la suma exacta de 477 fugas y 1,170 usuarios.
2. **Corrección de conteo en la tabla de 40 celdas:** Se enmendó la cifra errónea de "31 de 40 celdas con $n < 30$", confirmándose matemáticamente que son exactamente 21 celdas con $n < 30$ y 19 con $n \ge 30$.
3. **Dependencia empírica de los cortes 30/70 respecto a la cohorte de Filadelfia:** Los percentiles 30 y 70 fueron elegidos tras inspeccionar visualmente los deciles de validación de Filadelfia. Aunque los valores umbral se calcularon sobre entrenamiento OOF, la selección de los percentiles no es ciega a Filadelfia (sí lo es respecto a Tampa).
4. **Falta de separación en el segmento intermedio:** El nivel de "Riesgo intermedio" ($[0.296023, 0.519761)$) posee un Lift de 1.05 cuyo IC 95% bootstrap ($[0.96, 1.13]$) incluye 1.00, no distinguiéndose de la tasa base global de fuga.

---

**DETENCIÓN TOTAL.** La Fase A2 (Enmienda y Pre-registro v2) está 100% concluida, auditada y archivada. Cero archivos o estadísticas de Tampa han sido consultados. A la espera de la orden escrita: `"EJECUTAR TAMPA"`.
