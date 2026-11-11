# ERRATAS Y ACLARACIONES METODOLÓGICAS DE LA FASE A2
**Documento formal complementario e independiente**  
**Fecha:** 2026-10-12  
**Estado:** Documento inmutable anexo al `reporte_faseA2.md` y `preregistro_tampa_v2.json`.

---

## 1. E3d — Descarte de las 11 variables de sesiones / BG-NBD
- **Texto anterior:** Se indicaba erróneamente una comparación "0.7486 vs 0.7450" referida de manera imprecisa a la validación.
- **Corrección formal:**
  - En **validación**, el ROC-AUC ajustado es **0.74861** (30 variables, hiperparámetros optimizados) vs **0.74821** (19 variables comunes, hiperparámetros optimizados), lo que representa una diferencia de **$\Delta = +0.00040$**.
  - La decisión metodológica de descarte se basó formalmente en el rendimiento en **Validación Cruzada (CV de 5 pliegues)**:
    - ROC-AUC CV (30 variables): **0.74065**
    - ROC-AUC CV (19 variables): **0.74052**
    - Diferencia pareada en CV: **$\Delta = +0.00013$** (con desviación estándar muestral $s_{n-1} = 0.00094$).
    - Esta ganancia de $+0.00013$ se sitúa muy por debajo del umbral pre-especificado de parsimonia de **$+0.005$**, justificando rigurosamente el descarte de las 11 variables y la retención del espacio parsimonioso de 19 variables.

---

## 2. E3d — Descarte del meta-modelo de apilamiento (Stacking)
- **Texto anterior:** Se asociaba de forma confusa el valor $p = 0.29$ a la validación simple y se reportaba el Brier de forma incompleta.
- **Corrección formal:**
  - En **validación**, el ROC-AUC fue **0.74660** (modelo de apilamiento / Stacking) vs **0.74552** (XGBoost base `MODELO-100`), con una diferencia puntual de **$+0.00108$**.
  - El valor **$p = 0.29$** corresponde estrictamente a la prueba de diferencias pareadas en **Validación Cruzada (CV de 5 pliegues)**, donde la ganancia media fue de apenas **$+0.00037$** ($t = 1.18, p = 0.29$), indicando ausencia de significación estadística.
  - Comportamiento del error de Brier:
    - **Validación:** el apilamiento incrementó el error de Brier de **0.19814** (XGBoost base) a **0.19873** (Stacking), empeorando la calibración.
    - **Predicciones fuera de pliegue (OOF):** el error de Brier se degradó de **0.19979** (XGBoost base) a **0.20027** (Stacking).
  - En consecuencia, la arquitectura de apilamiento fue descartada por falta de ganancia robusta en discriminación y por degradación sistemática de la calibración probabilística.

---

## 3. E7 y E7a — Precisión en la formulación de la varianza binomial
- **Texto anterior:** Se empleó la expresión abreviada "$p(1-p) \to 0$".
- **Corrección formal:**
  - Se sustituye dicha expresión por: **"menor $p(1-p)$ (en el tercil bajo $p < 0.316$, es decir $p(1-p) \le 0.216$)"**.
  - Explicación: La varianza de una variable Bernoulli $p(1-p)$ alcanza su máximo teórico de $0.25$ en $p = 0.50$. En el tercil de baja probabilidad de fuga ($p < 0.316$), el producto $p(1-p)$ decrece monótonamente por debajo de $0.216$, lo que contribuye a una dispersión binomial reducida en dicho segmento en comparación con la región de máxima incertidumbre ($p \approx 0.5$).

---

## 4. ECE — Asimetría y sesgo en los intervalos de confianza bootstrap del ECE
- **Aclaración metodológica:**
  - El Expected Calibration Error (ECE) es un estimador estrictamente no negativo acotado inferiormente por cero ($\text{ECE} \ge 0$). Por construcción matemática, la distribución empírica de réplicas bootstrap del ECE está sesgada positivamente al alza respecto al estimador puntual muestral, situándose el valor puntual típicamente junto al límite inferior del intervalo bootstrap.
  - Por esta propiedad estructural del estimador, los intervalos de confianza bootstrap del ECE **no se utilizan como prueba de hipótesis formal para contrastar el modelo crudo frente al isotónico**, debiendo emplearse en su lugar métricas propias de puntuación probabilística continua como el Brier Score OOF anidado pliegue a pliegue.

---

## 5. Alcance del aislamiento de Tampa y certificación de acceso previo
### Registro de accesos previos a datos de Tampa anteriores a la Etapa 1:
Antes del inicio de la Etapa 1 (construcción del dataset multicorte), los datos correspondientes a la ciudad de Tampa fueron procesados y consultados en una fase exploratoria preliminar (diseño monocorte con corte temporal único al 2019-01-01 y partición de 43 variables):

1. **`modelo/generar_dataset.py` (Script de pipeline inicial):**
   - **Ruta leída:** `data/processed/sentimiento/review_tampa_sentimiento.parquet`
   - **Ruta generada:** `data/processed/modelo/dataset_prueba_tampa.parquet` (corte fijo 2019-01-01, 1,970 usuarios).
   - **Cálculo:** Generación de variables agregadas y asignación de etiquetas de fuga bajo corte monocorte.

2. **`scratch/analizar_correlaciones.py`:**
   - **Ruta leída:** `data/processed/modelo/dataset_prueba_tampa.parquet`
   - **Cálculo:** Inspección dimensional (`shape`), sin cómputo de métricas sobre la partición de prueba.

3. **`scratch/verificaciones_y_experimentos.py`:**
   - **Ruta leída:** `data/processed/modelo/dataset_prueba_tampa.parquet`
   - **Cálculo:** Evaluación exploratoria de modelos XGBoost monocorte preliminares con 42 y 39 variables sobre Tampa (`auc_test_42`, `auc_test_39`).

4. **`scratch/entrenar_evaluar_modelos.py`:**
   - **Ruta leída:** `data/processed/modelo/dataset_prueba_tampa.parquet`
   - **Cálculo:** Ajuste preliminar de modelos M0 (regresión logística), M1, M2 y M3 monocorte (43 variables). Se evaluaron métricas en `test_tampa` y se almacenaron en `data/processed/modelo/metricas_experimento.json`:
     - ROC-AUC: M0 (0.7021), M1 (0.7295), M2 (0.7226), M3 (0.7317).
     - PR-AUC: M0 (0.5731), M1 (0.6252), M2 (0.6078), M3 (0.6236).
     - Brier: M0 (0.2137), M1 (0.2046), M2 (0.2070), M3 (0.2037).
     - Bootstrap pareado (M2-M1, M3-M1, M3-M2) y curvas de calibración en 5 bins uniformes.

5. **`scratch/analisis_modelos_fase2.py`:**
   - **Ruta leída:** `data/processed/modelo/dataset_prueba_tampa.parquet`
   - **Cálculo:** Deciles de calibración en Tampa, matrices de confusión en Tampa para M1 y M3 (umbral 0.5, top 10%, top 20%, top 30%), precisión, recall y lift.

### Verificación de la construcción del pipeline multicorte:
El pipeline multicorte (`scratch/ejecutar_etapa1_datos.py` y `modelo/etiquetar.py`, `modelo/caracteristicas.py`) fue construido y ejecutado **exclusivamente sobre los datos de Filadelfia** (`review_philadelphia_sentimiento.parquet`), acumulando 5 cortes temporales semestrales (2017-01-01 a 2019-01-01) con 23,306 observaciones de entrenamiento. Tampa no fue consultado ni procesado durante ninguna etapa de la ingeniería de características multicorte, selección de 19 variables ni ajuste de hiperparámetros.

### Certificación formal:
> **"Tampa no fue accedido en las Fases A y A2 ni durante la construcción del pipeline multicorte; sí fue evaluado en una fase exploratoria anterior con un diseño distinto, cuyos resultados pudieron informar el diseño y las expectativas de E10d."**
