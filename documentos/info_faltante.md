# Información Técnica Suplementaria y Metadatos de Reproducibilidad

**Archivo:** `documentos/info_faltante.md`  
**Propósito:** Consolidar con rigor técnico y analítico las especificaciones de hiperparámetros, benchmarks lineales, constantes de sentimiento, catálogo funcional de scripts de auditoría (14 a 21) y detalles del entorno de ejecución que residían en artefactos JSON y scripts pero que no estaban detallados en la prosa de los reportes previos.  
**Criterio de integridad:** No duplica ni modifica los archivos de avance ya existentes (`reporte_final.md`, `reporte_faseA2.md`, `reporte_tampa.md`, `pre_paper.md`, `anexo_erratas_pre_paper.md`), los cuales se conservan inalterados.

---

## 1. Especificación Completa de Hiperparámetros de los Modelos

La búsqueda de hiperparámetros se ejecutó mediante `RandomizedSearchCV` sobre 100 iteraciones en la matriz de entrenamiento de Filadelfia (23,306 observaciones), evaluada mediante validación cruzada anidada de 5 pliegues agrupada estrictamente por `user_id` (`StratifiedGroupKFold`, `random_state=42`).

### 1.1 Hiperparámetros Óptimos Seleccionados (Congelados en Producción)

Fuente: `data/processed/modelo/metricas_experimento.json` y modelos serializados en `data/processed/modelo/modelos_entrenados/`:

| Parámetro | M1 (19 Variables Comunes) | M2 (19 Comunes + 12 VADER) | M3 (19 Comunes + 12 BERT) |
| :--- | :---: | :---: | :---: |
| **`n_estimators`** | **200** | 100 | 100 |
| **`max_depth`** | **3** | 5 | 4 |
| **`learning_rate`** | **0.05** | 0.05 | 0.05 |
| **`subsample`** | **0.8** | 0.8 | 0.8 |
| **`colsample_bytree`** | **0.8** | 1.0 | 0.8 |
| **`min_child_weight`** | **3** | 3 | 1 |
| **`tree_method`** | `hist` | `hist` | `hist` |
| **`objective`** | `binary:logistic` | `binary:logistic` | `binary:logistic` |
| **`eval_metric`** | `logloss` | `logloss` | `logloss` |

*Observación técnica:* El modelo parsimonioso M1 convergió a una profundidad de árbol baja (`max_depth = 3`) con mayor número de estimadores (`n_estimators = 200`), lo que favorece una superficie de decisión suave y previene el sobreajuste de interacción entre características.

### 1.2 Espacio de Distribución de Búsqueda Original
* `n_estimators`: `[100, 200, 300]`
* `max_depth`: `[3, 4, 5, 6, 8]`
* `learning_rate`: `[0.01, 0.03, 0.05, 0.1]`
* `subsample`: `[0.6, 0.7, 0.8, 0.9, 1.0]`
* `colsample_bytree`: `[0.6, 0.7, 0.8, 0.9, 1.0]`
* `min_child_weight`: `[1, 3, 5, 7]`

---

## 2. Benchmark Lineal: Modelo M0 (Regresión Logística Base)

Para aislar la ganancia de capacidad no lineal aportada por XGBoost frente a una formulación lineal estándar, se ajustó un modelo base lineal (M0) utilizando regresión logística con regularización L2 (`C=1.0`) y estandarización de variables (`StandardScaler`), entrenado sobre las variables canónicas de recencia y volumen.

Fuente: `data/processed/modelo/metricas_experimento.json`:

| Métrica de Evaluación | M0: Regresión Logística Base | M1: XGBoost Parsimonioso (`MODELO-100`) | Ganancia No Lineal ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Validación Filadelfia: ROC-AUC** | 0.6916 | **0.7455** | **+0.0539** |
| **Validación Filadelfia: PR-AUC** | 0.5644 | **0.6445** | **+0.0801** |
| **Validación Filadelfia: Brier Score** | 0.2161 | **0.1981** | **-0.0180** |
| **Prueba Tampa: ROC-AUC** | 0.7021 | **0.7355** | **+0.0334** |
| **Prueba Tampa: PR-AUC** | 0.5731 | **0.6336** | **+0.0605** |
| **Prueba Tampa: Brier Score** | 0.2137 | **0.2021** | **-0.0116** |

*Valor para el paper:* Provee el contraste formal que demuestra que el problema de churn en Yelp posee interacciones no lineales y efectos de umbral significativos que superan a una regresión logística tradicional, pero que son completamente capturados por árboles de profundidad 3 sin requerir embeddings de texto.

---

## 3. Promedios Esperados de Sentimiento y Formulación de Residuos

Para calcular las características de residuo afectivo sin fuga prospectiva, se pre-calcularon los valores esperados de polaridad condicionados por el número entero de estrellas utilizando exclusivamente reseñas publicadas antes de la fecha de corte ($`T_{\text{corte}} = \text{2019-01-01}`$) en Filadelfia.

Fuente: `data/processed/modelo/promedios_esperados_sentimiento.json`:

| Calificación en Estrellas ($Stars$) | $\mathbb{E}[VADER \mid Stars]$ | $\mathbb{E}[BERT \mid Stars]$ |
| :---: | :---: | :---: |
| **1.0 estrella** | -0.159736 | 1.694129 |
| **2.0 estrellas** | +0.316119 | 2.314705 |
| **3.0 estrellas** | +0.668300 | 3.114835 |
| **4.0 estrellas** | +0.857223 | 3.949966 |
| **5.0 estrellas** | +0.881789 | 4.381052 |

### Formulación Matemática de los Residuos a Nivel de Reseña
Para la reseña $j$ del usuario $i$:
```math
\text{residuo\_vader}_{i,j} = \text{puntaje\_vader}_{i,j} - \mathbb{E}[VADER \mid \text{stars}_{i,j}]
```
```math
\text{residuo\_bert}_{i,j} = \text{estrellas\_bert}_{i,j} - \mathbb{E}[BERT \mid \text{stars}_{i,j}]
```

A partir de estos residuos a nivel transaccional, se extrajeron a nivel de usuario en observación:
* Promedio del residuo: `vader_residuo_medio_obs`, `bert_residuo_medio_obs`.
* Promedio del residuo absoluto (magnitud de divergencia texto vs calificación): `vader_residuo_abs_medio_obs`, `bert_residuo_abs_medio_obs`.
* Último residuo registrado: `vader_residuo_ultimo_obs`, `bert_residuo_ultimo_obs`.
* Pendiente temporal de la regresión lineal del residuo vs días: `vader_residuo_pendiente_obs`, `bert_residuo_pendiente_obs`.

---

## 4. Parámetros Técnicos del Pipeline de Procesamiento de Lenguaje Natural (NLP)

### 4.1 Modelo BERT Multilingüe
* **Identificador de modelo:** `nlptown/bert-base-multilingual-uncased-sentiment` (Hugging Face Transformers).
* **Entrada:** Texto crudo de la reseña en inglés (truncado a `LARGO_MAX = 256` tokens).
* **Inferencia:** Evaluado por lotes con PyTorch (`torch.no_grad()`), procesando batches secuenciales con guardado automático de archivos parquet parciales en `data/processed/sentimiento/parciales/bert_<ciudad>_<lote>.parquet` para tolerancia a fallos.
* **Cálculo de Estrellas Continuas:**
  Sean $`p_1, p_2, p_3, p_4, p_5`$ las probabilidades resultantes de la capa Softmax para las clases de 1 a 5 estrellas:
  ```math
  \text{estrellas\_bert} = \sum_{k=1}^5 k \cdot p_k
  ```
  ```math
  \text{confianza\_bert} = \max_{k \in \{1,\dots,5\}} p_k
  ```

### 4.2 Modelo VADER
* **Librería:** `vaderSentiment.vaderSentiment.SentimentIntensityAnalyzer`.
* **Métrica extraída:** `compound` (score unidimensional normalizado entre $-1.0$ y $+1.0$).

---

## 5. Formulación Matemática de las 19 Variables Comunes de Producción

Implementadas en `modelo/caracteristicas.py`:

1. `n_resenas_obs`: $`|R_{\text{obs}}|`$, conteo de reseñas del usuario en $`[T_{\text{corte}}-12, T_{\text{corte}}]`$.
2. `n_meses_obs`: Número de meses calendarios únicos con al menos 1 reseña en observación.
3. `dias_activo_obs`: $`\max(t_j) - \min(t_j)`$, donde $`t_j`$ es la fecha de la reseña en días.
4. `recencia_dias_obs`: $`T_{\text{corte}} - \max(t_j)`$, días desde la última reseña hasta la fecha de corte.
5. `intervalo_medio_resenas_dias_obs`: $`\frac{\text{dias\_activo\_obs}}{|R_{\text{obs}}| - 1}`$ si $`|R_{\text{obs}}| > 1`$, o $0.0$ si $`|R_{\text{obs}}| = 1`$.
6. `cadencia_mensual_obs`: $`\frac{|R_{\text{obs}}|}{\text{n\_meses\_obs}}`$.
7. `n_negocios_obs`: Número de identificadores únicos `business_id` evaluados por el usuario en observación.
8. `ratio_negocios_unicos_obs`: $`\frac{\text{n\_negocios\_obs}}{|R_{\text{obs}}|}`$.
9. `n_resenas_previas`: Conteo de reseñas históricas del usuario con fecha $`t < T_{\text{corte}} - 12\text{ meses}`$.
10. `antiguedad_primera_resena_dias`: $`T_{\text{corte}} - t_{\text{primera\_historica}}`$.
11. `ratio_obs_vs_total`: $`\frac{|R_{\text{obs}}|}{|R_{\text{obs}}| + \text{n\_resenas\_previas}}`$.
12. `stars_media_obs`: $`\frac{1}{|R_{\text{obs}}|} \sum_{j} s_j`$, media aritmética de estrellas en observación.
13. `stars_std_obs`: Desviación estándar muestral de las estrellas ($0.0$ si $`|R_{\text{obs}}| = 1`$).
14. `stars_min_obs`: $`\min_{j}(s_j)`$.
15. `stars_max_obs`: $`\max_{j}(s_j)`$.
16. `stars_primera_obs`: Calificación de la reseña con menor fecha en la ventana.
17. `stars_ultima_obs`: Calificación de la reseña con mayor fecha en la ventana.
18. `stars_delta_obs`: $`\text{stars\_ultima\_obs} - \text{stars\_primera\_obs}`$.
19. `pendiente_stars_obs`: Pendiente de la regresión lineal por mínimos cuadrados ordinarios (OLS) de las calificaciones $`s_j`$ frente a los días transcurridos $`t_j - \min(t_k)`$ dentro de la ventana de observación ($0.0$ si $`|R_{\text{obs}}| < 2`$ o si todas las reseñas ocurrieron el mismo día).

---

## 6. Catálogo Técnico Consolidado de los Scripts de Auditoría (14 al 21)

La siguiente tabla compila la especificación funcional, archivos de entrada y salida, comando de ejecución y hash criptográfico de los 8 scripts generados durante las auditorías de consistencia:

| Script | Propósito Técnico | Entradas Clave | Salidas Generadas | SHA-256 |
| :--- | :--- | :--- | :--- | :--- |
| **`scripts/14_investigar_inconsistencias.py`** | Audita y reconcilia el vector de predicción de Tampa que generaba discrepancia entre el ECE reportado (1.51 pp) y el empírico (1.98 pp). | `resultados_final.json`, `dataset_prueba_tampa.parquet` | Reemisión matemática de tabla de deciles canónica. | `c1a9b56e836fc2c12a82edaa5f30186feb3f51ee10846d63708147ac3c2412e0` |
| **`scripts/15_investigar_origen_markdown.py`** | Localiza en el sistema de archivos el origen del texto de la tabla de deciles desfasada para certificar la causa raíz. | `documentos/reporte_tampa.md`, logs de auditoría | Reporte forense del desfasaje por transcripción. | `8951bc8adbc27672334a6730e1769cb927f4e5f4092013c4d46905907a59dc2a` |
| **`scripts/16_investigar_m1_previo_y_columnas.py`** | Comprueba que el ROC-AUC de 0.6513 en M1 previo se debió a permutación de 17 columnas y reevalúa con alineación por nombre. | `m1_xgboost_base.joblib`, `m1_xgboost_base_columnas.json` | Confirmación de ROC-AUC = 0.7295 para M1 previo alineado. | `55bd4825fe8d1947af4bc5b02a3674375f5ca6631616a3a23d2378c9cd8d214d` |
| **`scripts/17_experimento_monocorte_vs_multicorte.py`** | Experimento controlado que entrena un modelo monocorte estricto (4,621 filas) vs multicorte (23,306 filas) para aislar la ganancia. | `dataset_entrenamiento_philadelphia.parquet` | Cifras oficiales de ganancia (+0.0063 en Filadelfia, +0.0060 en Tampa). | `17fffde402a467a805837f1477bc8be2ff39085b64a97f6891b29967820be895` |
| **`scripts/18_investigar_cv_etapa3_y_usuarios_tampa.py`** | Audita el código de agrupamiento por `user_id` en CV de Etapa 3 y rectifica el conteo real de Tampa (3,734 usuarios). | `ejecutar_etapa3_modelado.py`, `dataset_prueba_tampa.parquet` | Confirmación de cero data leakage y rectificación de errata 1,970. | `e3058bb25f6cab3d522a2331906419a4faa638f26edf007f0ce6b4a45cd409ee` |
| **`scripts/19_calcular_hash_anexo.py`** | Calcula el hash SHA-256 de las erratas del anexo técnico. | `documentos/anexo_erratas_pre_paper.md` | Registro de hash inmutable en consola. | `4c83a90728de50dd50cb0dab27a81dc017e1ff96fbd182bc21c04b5311b3279a` |
| **`scripts/20_leer_paper_word.py`** | Extrae el texto íntegro del documento Word preliminar entregado al evaluador para análisis comparativo. | `Entrega_notebook/GRUPO_2_FASE_2_Paper.docx` | `Entrega_notebook/texto_paper_word_extraido.txt` | `2053f86e83a2ddd37c805ca3cc07c39182f29a1e153e943ef439acb506d20ef5` |
| **`scripts/21_actualizar_anexo_y_pre_paper.py`** | Actualiza el anexo con la certificación línea por línea de la CV y sincroniza `pre_paper.md` en raíz y `documentos/`. | `pre_paper.md`, `anexo_erratas_pre_paper.md` | Actualización de archivos y cálculo de hashes oficiales. | `b1fda74079edd8c2fda559a039a4949b2de2904a22ac0dd15a88dfb992b9d027` |

---

## 7. Especificación del Entorno de Ejecución y Hardware Registrado

* **Sistema Operativo:** Windows 11 Enterprise / Pro (64 bits, arquitectura x86_64, build `10.0.26100`).
* **Intérprete:** Python 3.12.3 (entorno virtual `.venv`).
* **Versiones Críticas de Librerías:**
  * `polars`: `2.0.0`
  * `pyarrow`: `26.0.0`
  * `pandas`: `3.0.6`
  * `numpy`: `2.5.4`
  * `scipy`: `1.18.1`
  * `scikit-learn`: `1.9.1`
  * `xgboost`: `3.4.1`
  * `lightgbm`: `4.7.0`
  * `torch`: `2.14.1+cpu`
  * `transformers`: `5.19.0`
  * `vaderSentiment`: `3.3.2`
  * `py3langid`: `0.4.0`
  * `statsmodels`: `0.15.0`
  * `venn-abers`: `1.5.4`
  * `joblib`: `1.6.0`
* **Semillas Globales Congeladas:**
  * Semilla global de reproducibilidad y bootstrap: `42`.
  * Semilla de partición determinista por hash: `7`.
