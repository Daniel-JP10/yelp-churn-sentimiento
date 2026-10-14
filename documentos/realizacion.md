# Informe de Realización y Cumplimiento del Proyecto

**Estado de Ejecución del Roadmap, Evidencia Empírica y Síntesis de Hallazgos Reales**  
*Proyecto: Sistema de Alerta Temprana para Predicción de Fuga de Clientes (Yelp Open Dataset)*  
*Autores: Daniel Andrés Jiménez Povea (`dpovea@utb.edu.co`) y Josué Morelo Castro (`Jomorelo@utb.edu.co`)*  
*Grupo 2 — Analítica y Minería de Datos — Universidad Tecnológica de Bolívar (2026)*

---

## 1. Balance General de Cumplimiento del Roadmap

El plan de trabajo original contemplaba una agenda de 9 hitos secuenciales para llevar el proyecto desde la definición teórica del problema hasta el despliegue de una herramienta interactiva. Al contrastar el mapa preliminar frente al estado del código y los experimentos:

* **8 hitos están cumplidos al 100%**, validados con datos reales, código ejecutable en Python, pruebas sintéticas y auditoría ciega pre-registrada.
* **1 hito (el último: la aplicación web interactiva) se encuentra pendiente**, no habiéndose iniciado el desarrollo de interfaces de usuario.

| Hito del Roadmap | Estado en Plan Original | Estado Real Actual | Componente en el Repositorio |
| :--- | :---: | :---: | :--- |
| **1. Definición operativa de churn y ventanas temporales** | Completado | **Cumplido al 100%** | Módulo [modelo/etiquetar.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/modelo/etiquetar.py) |
| **2. Selección de ciudad núcleo y ciudad de prueba** | Completado | **Cumplido al 100%** | Archivos [config.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/config.py) y [modelo/config_modelo.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/modelo/config_modelo.py) |
| **3. Selección del modelo** | Completado | **Cumplido al 100%** | Modelo [modelo_100_m1.json](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/data/processed/modelo/modelos_entrenados/modelo_100_m1.json) |
| **4. Preprocesamiento y muestreo del dataset** | Pendiente | **Cumplido al 100%** | Scripts `filter_*.py` y [limpieza/ejecutar_limpieza.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/limpieza/ejecutar_limpieza.py) |
| **5. Cálculo de scores de sentimiento** | Pendiente | **Cumplido al 100%** | Módulos VADER y BERT en [sentimiento/calcular_sentimiento.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/sentimiento/calcular_sentimiento.py) |
| **6. Ingeniería de características** | Pendiente | **Cumplido al 100%** | Extracción parsimoniosa en [modelo/caracteristicas.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/modelo/caracteristicas.py) |
| **7. Entrenamiento y evaluación del modelo** | Pendiente | **Cumplido al 100%** | Validación cruzada anidada 5-fold agrupada por usuario (`MODELO-100` M1) |
| **8. Evaluación de generalización** | Pendiente | **Cumplido al 100%** | Evaluación ciega pre-registrada sobre 3,734 usuarios de Tampa ([scripts/09_fase_b_evaluacion_tampa.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/scripts/09_fase_b_evaluacion_tampa.py)) |
| **9. Desarrollo y despliegue de la aplicación web** | Pendiente | **Pendiente** | Infraestructura de backend lista; interfaz web por implementar |

---

## 2. Desglose Técnico Hito a Hito: Qué se Hizo y Qué Evidencia Existe

### Hito 1: Definición Operativa de Churn y Ventanas Temporales
* **Problema resuelto:** En entornos no contractuales (Yelp), los clientes no tramitan bajas explícitas; la deserción ocurre de forma gradual y asíncrona.
* **Formulación matemática e higiene temporal:** Se implementó una partición estricta de la línea temporal alrededor de la fecha de corte ($T_{\text{corte}}$):
  1. *Ventana de observación:* $[T_{\text{corte}} - 12\text{ meses}, T_{\text{corte}}]$. Todas las variables predictoras proceden exclusivamente de reseñas registradas dentro de este periodo.
  2. *Ventana de predicción:* $(T_{\text{corte}}, T_{\text{corte}} + 12\text{ meses}]$.
  3. *Criterio de elegibilidad:* El usuario debe registrar actividad regular ($\ge 3$ reseñas en $\ge 2$ meses calendarios distintos durante observación).
  4. *Etiqueta binaria de fuga ($y$):*
     $$y_i = \begin{cases} 1 & \text{si el usuario no publica ninguna reseña en la ventana de predicción} \\ 0 & \text{si publica al menos 1 reseña en la ventana de predicción} \end{cases}$$
* **Evidencia en código:** Implementado en [modelo/etiquetar.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/modelo/etiquetar.py), validado con pruebas sintéticas deterministas en [modelo/test_etiquetar.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/modelo/test_etiquetar.py).

### Hito 2: Selección de Ciudad Núcleo y Ciudad de Prueba
* **Justificación científica:** Los modelos espaciales sufren habitualmente de sesgo de vecindario (*neighborhood bias*). Entrenar y probar en la misma ciudad sobreestima la capacidad de generalización del sistema.
* **Selección adoptada:**
  * *Ciudad núcleo de desarrollo:* Filadelfia (PA). Concentra el mayor volumen histórico continuo de usuarios y comercios en el Yelp Open Dataset.
  * *Ciudad de prueba externa foránea:* Tampa (FL). Mercado independiente con distinta dinámica turística y geográfica, aislado completamente de las fases de entrenamiento y selección de variables.
* **Evidencia en código:** Rutas y filtros fijos en [config.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/config.py) y [modelo/config_modelo.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/modelo/config_modelo.py).

### Hito 3: Selección del Modelo y Superación de la Regresión Cuantílica
* **Premisa inicial vs solución real:** En la propuesta preliminar se concibió un esquema de "XGBoost con pérdida cuantílica asimétrica" para derivar niveles de alerta (verde, amarillo, rojo). La auditoría experimental demostró que la regresión cuantílica de pérdida pinball no produce probabilidades continuas bien calibradas ni permite realizar descomposiciones de fiabilidad probabilística (Brier Score, descomposición de Murphy).
* **Solución adoptada:** Se implementó XGBoost clasificador directo con split histograma (`tree_method="hist"`), optimizado con `RandomizedSearchCV` sobre 100 combinaciones (`MODELO-100` M1) generando probabilidades crudas continuas, acoplado a una segmentación poblacional por percentiles fijos pre-registrados ($\tau_{\text{bajo}} = 0.296023$, $\tau_{\text{alto}} = 0.519761$).
* **Evidencia en código:** Serializado como `modelo_100_m1.json` en `data/processed/modelo/modelos_entrenados/`.

### Hito 4: Preprocesamiento y Muestreo del Dataset
* **Desafío técnico:** El dataset original de Yelp consta de 8.82 GB de archivos JSON crudos (más de 6.9 millones de reseñas y 1.9 millones de usuarios).
* **Solución implementada:**
  1. *Filtrado en streaming:* Lectura perezosa (*lazy evaluation*) mediante `polars.scan_ndjson` con procesamiento en streaming, extrayendo en cascada negocios de Filadelfia y Tampa ([filter_business.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/filter_business.py)), reseñas vinculadas ([filter_reviews.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/filter_reviews.py)) y usuarios asociados ([filter_users.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/filter_users.py)).
  2. *Limpieza y detección de idioma:* Filtrado por idioma inglés usando `py3langid`, eliminación de reseñas cortas (< 15 caracteres) y negocios cerrados.
  3. *Sincronización de integridad:* Algoritmo de consistencia relacional mutua en [limpieza/sincronizar_integridad.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/limpieza/sincronizar_integridad.py) para asegurar que ninguna reseña apunte a un usuario descartado y viceversa.
* **Evidencia de salida:** Datos limpios y estructurados en `data/processed/limpio/`.

### Hito 5: Cálculo de Scores de Sentimiento (NLP)
* **Modelos integrados:**
  1. *VADER:* Modelo léxico rule-based adaptado a textos de redes sociales, generando el puntaje compuesto normalizado $[-1, +1]$ ([sentimiento/puntaje_vader.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/sentimiento/puntaje_vader.py)).
  2. *BERT Multilingüe:* Modelo pre-entrenado profundo `nlptown/bert-base-multilingual-uncased-sentiment` evaluado por lotes mediante PyTorch con guardado de parciales en disco ([sentimiento/puntaje_bert.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/sentimiento/puntaje_bert.py)), asignando estrellas continuas ($1.0$ a $5.0$) y probabilidades de softmax.
* **Higiene en residuos de sentimiento:** Los residuos frente a la calificación esperada ($VADER - \mathbb{E}[VADER \mid Stars]$) se calcularon condicionando estrictamente con datos previos a la fecha de corte, preservando la causalidad temporal.
* **Evidencia de salida:** Tablas generadas en `data/processed/sentimiento/` (`review_philadelphia_sentimiento.parquet` y `review_tampa_sentimiento.parquet`).

### Hito 6: Formulación e Ingeniería de Características
* **Evolución del espacio de características:**
  * Se diseñaron inicialmente 43 variables divididas en tres bloques: 19 comunes de actividad/estrellas, 12 de dinámica VADER y 12 de dinámica BERT ([modelo/caracteristicas.py](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/modelo/caracteristicas.py)).
  * *Prevención de fuga retrospectiva:* Se prohibió formalmente el uso de la tabla `user_limpio` del final del dataset (2022) y métricas acumulativas como `useful`, `funny` o `fans`. La antigüedad histórica (`n_resenas_previas`, `antiguedad_primera_resena_dias`) se reconstruyó exclusivamente desde el log transaccional de reseñas previas a $T_{\text{corte}}$.
  * *Poda parsimoniosa (Ablación Fase A2):* Se descartaron 11 variables complejas de sesiones BG-NBD y un meta-modelo de apilamiento (*Stacking*) al comprobar que su aporte en validación cruzada fue nulo ($\Delta \text{CV} = +0.00013$, $p=0.29$) frente al umbral pre-fijado de $+0.005$, reteniendo el núcleo parsimonioso de 19 variables comunes.
* **Evidencia de salida:** Datasets en `data/processed/modelo/` (`dataset_entrenamiento_philadelphia.parquet` con 23,306 filas y `dataset_prueba_tampa.parquet` con 3,734 filas).

### Hito 7: Entrenamiento y Evaluación del Modelo
* **Esquema de validación cruzada:** 5 pliegues anidados agrupados estrictamente por `user_id` (`StratifiedGroupKFold`) sobre los 12,003 usuarios únicos de Filadelfia. Cada modelo exterior se ajustó únicamente sobre `train_out_idx`, garantizando cero contaminación en `test_out_idx`.
* **Cifras de validación interna oficial (Filadelfia, N = 1,170):**
  * ROC-AUC: **0.7455** (IC 95%: [0.7168, 0.7726]).
  * PR-AUC: **0.6445**.
  * Brier Score: **0.1981**.
  * ECE (10 deciles): **0.0210** (2.10 pp).
* **Experimento controlado multicorte vs monocorte:** El modelo multicorte (23,306 filas) superó al monocorte análogo (4,621 filas) en **+0.0063 de ROC-AUC** ($p = 0.1800$), con **+0.0127 de PR-AUC** y reducción de **-0.0028 en Brier Score**, demostrando que el diseño multicorte estabiliza la estimación sin alterar artificialmente la frontera de clases.

### Hito 8: Evaluación de Generalización en Tampa (Prueba Externa Ciega)
* **Protocolo inmutable:** Evaluación ejecutada una sola vez bajo el protocolo pre-registrado congelado [preregistro_tampa_v2.json](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/preregistro_tampa_v2.json) sobre 3,734 usuarios foráneos (40.68% tasa de fuga).
* **Resultados de discriminación y sentimiento:**
  * M1 (`MODELO-100` 19 Comunes): ROC-AUC = **0.7355** (IC 95%: [0.7205, 0.7513]), PR-AUC = **0.6336**, Brier = **0.2021**.
  * M2 (+ VADER): ROC-AUC = **0.7353** ($\Delta = -0.0002$, Holm $p = 0.8440$).
  * M3 (+ BERT): ROC-AUC = **0.7366** ($\Delta = +0.0011$, Holm $p = 0.3300$).
* **Calibración y transferencia cross-domain:**
  * Pendiente logística de Cox: $\beta = \mathbf{1.0257}$ (IC 95%: [0.9375, 1.1265]).
  * Calibration-in-the-large: $\text{CITL} = \mathbf{-0.0712}$.
  * Expected Calibration Error: $\text{ECE} = \mathbf{1.51 \text{ pp}}$ ($0.0151$).
  * Error medio absoluto con signo: **+1.45 pp** (media predicha 42.13% vs tasa real 40.68%).
* **Priorización operativa:** Precisión del **74.06%** en el Top 10% de mayor riesgo ($k = 374$), con un Lift de **1.821**.
* **Incertidumbre epistémica:** Semiamplitud media bootstrap de **3.72 pp** en 200 réplicas empaquetadas, cuantificando la estabilidad del estimador.

### Hito 9: Desarrollo y Despliegue de la Aplicación Web
* **Estado actual:** **Pendiente / No realizado.**
* **Detalle técnico:** En el repositorio actual no se ha desarrollado la interfaz visual (FastAPI, Flask, Streamlit o frontend React/HTML). Sin embargo, todos los componentes analíticos necesarios para su integración están terminados y disponibles:
  1. El modelo serializado nativo `modelo_100_m1.json`.
  2. Los umbrales pre-registrados de clasificación: $\tau_{\text{bajo}} = 0.296023$ (alerta verde) y $\tau_{\text{alto}} = 0.519761$ (alerta roja).
  3. La función de transformación de variables para procesar el historial de cualquier usuario y generar el vector de entrada de 19 variables.

---

## 3. Síntesis de los Hallazgos Científicos Reales para el Paper

La agenda de investigación arroja cuatro aportes científicos reales de alto impacto para la literatura y la práctica de Machine Learning:

```mermaid
graph TD
    A[Yelp Open Dataset: 23,306 obs en Filadelfia] --> B[Diseño Multicorte Longitudinal 5 Cortes]
    B --> C[Espacio Parsimonioso: 19 Variables Comunes]
    C --> D1[Aporte 1: Falsación del Sentimiento NLP<br/>Holm p = 0.8440 y p = 0.3300]
    C --> D2[Aporte 2: Beneficio Real Multicorte<br/>+0.0063 Val. / +0.0060 Tampa]
    C --> D3[Aporte 3: Calibración Cross-Domain<br/>Beta = 1.0257, ECE = 1.51 pp]
    C --> D4[Aporte 4: Desmitificación Incertidumbre<br/>Bandas Bootstrap = 3.72 pp Epistémicas]
    D1 & D2 & D3 & D4 --> E[Prueba Externa Tampa: 3,734 usuarios<br/>Precisión Top 10% = 74.06%, Lift = 1.821]
```

1. **Falsación del valor del sentimiento en churn de UGC:** Refuta la asunción común de que NLP siempre mejora los modelos predictivos. En plataformas con calificaciones explícitas, las estrellas y la recencia absorben la señal afectiva. Prescindir de BERT/VADER ahorra cómputo masivo en producción sin pérdida de exactitud.
2. **Cuantificación objetiva del diseño multicorte:** Prueba que la acumulación longitudinal de cortes temporales aporta una mejora real pero moderada (+0.0060 AUC), estabilizando parámetros y reduciendo la varianza del Brier Score.
3. **Transferencia geográfica de calibración:** Demuestra que la probabilidad cruda de árboles con split histograma retiene su fiabilidad en dominios foráneos sin necesidad de recalibración obligatoria, y evidencia los peligros de la regresión isotónica (empates artificiales y sobreajuste OOF).
4. **Desmitificación de las bandas bootstrap:** Aclara que el remuestreo de entrenamiento mide estrictamente la incertidumbre epistémica del estimador (3.72 pp), no la probabilidad del evento Bernoulli de un individuo particular.

---

## 4. Tabla Oficial y Definitiva de Métricas Canónicas

| Entorno / Cohorte | Modelo Evaluado | Espacio de Variables | N | ROC-AUC | IC 95% ROC-AUC | PR-AUC | Brier Score | ECE (10 Deciles) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validación Filadelfia**<br>*(Corte 2019-01-01)* | **Baseline Monocorte** | 19 Comunes (4,621 train) | 1,170 | **0.7393** | [0.7109, 0.7671] | **0.6318** | **0.2010** | — |
| | **`MODELO-100` M1 (Oficial)** | 19 Comunes (23,306 train) | 1,170 | **0.7455** | [0.7168, 0.7726] | **0.6445** | **0.1981** | **0.0210** |
| | *Ganancia Multicorte Val.* | — | — | *+0.0063* | *[-0.0034, +0.0162]* | *+0.0127* | *-0.0028* | — |
| **Prueba Externa Tampa**<br>*(Corte 2019-01-01)* | **M1 Previo (Monocorte alin.)** | 19 Comunes (monocorte base) | 3,734 | **0.7295** | [0.7138, 0.7452] | **0.6252** | **0.2046** | **0.0195** |
| | **`MODELO-100` M1 (Primaria E10a)**| 19 Comunes (multicorte) | 3,734 | **0.7355** | [0.7205, 0.7513] | **0.6336** | **0.2021** | **0.0151** |
| | **`MODELO-100` M2** | 19 Comunes + 12 VADER | 3,734 | **0.7353** | [0.7198, 0.7512] | **0.6322** | **0.2021** | **0.0196** |
| | **`MODELO-100` M3** | 19 Comunes + 12 BERT | 3,734 | **0.7366** | [0.7214, 0.7525] | **0.6357** | **0.2017** | **0.0188** |
| | *Ganancia Multicorte Tampa* | — | — | *+0.0060* | *—* | *+0.0084* | *-0.0025* | — |

---

## 5. Priorización Operativa y Matrices de Confusión en Tampa

### Niveles Poblacionales de Riesgo ($\tau_{\text{bajo}} = 0.296023, \tau_{\text{alto}} = 0.519761$)

| Nivel de Alerta | Rango de Probabilidad | Usuarios ($n$) | % Cohorte Tampa | Fugas Reales | Tasa de Fuga | IC Wilson 95% | Lift Poblacional |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bajo (Verde)** | $p < 0.296023$ | 1,004 | 26.89% | 147 | **14.64%** | [12.59%, 16.96%] | **0.360** (IC: [0.310, 0.411]) |
| **Medio (Amarillo)**| $0.296023 \le p \le 0.519761$ | 1,499 | 40.14% | 600 | **40.03%** | [37.57%, 42.53%] | **0.984** (IC: [0.936, 1.031]) |
| **Alto (Rojo)** | $p > 0.519761$ | 1,231 | 32.97% | 772 | **62.71%** | [59.98%, 65.37%] | **1.542** (IC: [1.483, 1.601]) |
| **Total** | — | **3,734** | **100.00%** | **1,519** | **40.68%** | — | **1.000** |

### Cortes Operativos por Capacidad Presupuestaria (Top-k%)

| Esfuerzo de Campaña | k Usuarios | Umbral $p$ | TP | FP | FN | TN | Precisión | IC Wilson 95% | Sensibilidad (Recall) | Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top 10%** | 374 | 0.6697 | 277 | 97 | 1,242 | 2,118 | **74.06%** | [69.39%, 78.25%] | 18.24% | **1.821** |
| **Top 20%** | 747 | 0.5927 | 500 | 247 | 1,019 | 1,968 | **66.93%** | [63.48%, 70.21%] | 32.92% | **1.645** |
| **Top 30%** | 1,121 | 0.5326 | 708 | 413 | 811 | 1,802 | **63.16%** | [60.29%, 65.93%] | 46.61% | **1.553** |
