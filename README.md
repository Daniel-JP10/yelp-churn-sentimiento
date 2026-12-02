# Predicción del abandono de usuarios de Yelp mediante XGBoost y sentimiento en Filadelfia y Tampa

**Sistema de alerta temprana de fuga de clientes en una plataforma no contractual, con entrenamiento multicorte en Filadelfia y prueba externa pre-registrada en Tampa (Yelp Open Dataset).**

*Autores: Daniel Andrés Jiménez Povea y Josué Morelo Castro*


---

## 1. Resumen

### Pregunta de investigación
> ¿En qué medida la evolución del sentimiento expresado en las reseñas de un usuario, combinada con su patrón de actividad, permite anticipar su abandono de una plataforma de reseñas, tomando como caso de estudio Yelp?

En Yelp no existe una cancelación explícita: el usuario simplemente deja de escribir reseñas. Por eso la fuga se define de forma operativa como la **ausencia de reseñas durante los 12 meses posteriores a una fecha de corte**, y detectarla cuando ya ocurrió llega tarde para intervenir.

### Objetivos
* **General:** evaluar el aporte del sentimiento de las reseñas, combinado con la actividad del usuario, a la predicción de su abandono mediante XGBoost, con entrenamiento en Filadelfia y prueba externa en Tampa.
* **Específicos:**
  1. Construir y validar un modelo de riesgo con variables de actividad y calificación, bajo una definición de fuga que impida la fuga de información temporal.
  2. Comparar el desempeño con y sin variables de sentimiento (VADER y BERT) mediante contrastes pareados en la ciudad de prueba.
  3. Evaluar la calibración y la capacidad de priorización del modelo en Tampa, ciudad no usada en el entrenamiento.

### Hallazgos principales
1. **La actividad reciente concentra la señal.** M1 (19 variables de actividad y calificación) alcanzó en Tampa un ROC-AUC de **0.7355** (IC 95%: 0.7205–0.7513), frente a 0.7455 en la validación de Filadelfia. Una regresión logística con solo recencia y volumen ya logra 0.7021; el árbol potenciado agrega +0.0334.
2. **El sentimiento no aporta una mejora detectable.** Agregar VADER cambió el ROC-AUC en **−0.0002** (p = 0.8440) y BERT en **+0.0011** (p = 0.3300); ambos intervalos ajustados por Holm incluyen el cero.
3. **La ventaja del multicorte es pequeña.** Frente a un monocorte con los mismos hiperparámetros, el multicorte ganó +0.0063 en Filadelfia y +0.0052 en Tampa, sin distinguirse de cero.
4. **La calibración se conserva sin recalibrar.** En Tampa: pendiente 1.0257 (IC 95%: 0.9375–1.1265), calibración global −0.0712 y ECE de **1.51 puntos porcentuales**.
5. **Priorización útil.** El 10% de usuarios de mayor riesgo tuvo una tasa de fuga de **74.06%**, frente a 40.68% en toda la cohorte (lift 1.821).
6. **La interpretación del modelo lo confirma.** Según SHAP, las variables de cadencia y actividad reúnen el **64.56%** de la contribución de M1 en Tampa y las de calificación en estrellas solo el **6.52%** (Figura 3).

---

## 2. Datos

* **Fuente:** [Yelp Open Dataset](https://www.yelp.com/dataset) (Yelp Inc.), descargado el 14 de septiembre de 2026; archivos JSON de negocios, reseñas y usuarios (8.82 GB en total con los demás archivos).
* **Delimitación geográfica:** a partir de los negocios, porque reseñas y usuarios no traen la ciudad.

| Ciudad | Etapa | Reseñas | Usuarios | Negocios |
| :--- | :--- | ---: | ---: | ---: |
| Filadelfia | Filtrado inicial | 967,517 | 279,847 | 14,567 |
| Filadelfia | Tras limpieza y sincronización | 888,280 | 209,217 | 14,567 |
| Tampa | Filtrado inicial | 454,833 | 165,687 | 9,048 |
| Tampa | Tras limpieza y sincronización | 406,831 | 122,374 | 9,048 |

Las reseñas van de febrero de 2005 a enero de 2022.

---

## 3. Metodología

### 3.1 Definición operativa de fuga
La unidad de análisis es el **usuario en una fecha de corte**.

* **Ventana de observación:** los 12 meses anteriores al corte, más el historial previo.
* **Ventana de predicción:** los 12 meses posteriores al corte.
* **Etiqueta:** `fuga = 1` si el usuario no publica ninguna reseña en la ventana de predicción; `0` en caso contrario.
* **Elegibilidad:** actividad regular, es decir, ≥ 3 reseñas en ≥ 2 meses calendario distintos de la ventana de observación.
* **Horizonte de 12 meses:** cercano al percentil 90 de los días entre reseñas consecutivas (352 días en Filadelfia, 396 en Tampa), calculado sin etiquetas.
* **Alcance:** como las reseñas se filtraron por los negocios de cada ciudad, la etiqueta describe el abandono del **mercado local** de Yelp, no necesariamente de toda la plataforma.

### 3.2 Diseño multicorte y conjuntos

| Conjunto | Cortes | Observaciones | Usuarios | Fugas |
| :--- | :--- | ---: | ---: | ---: |
| Entrenamiento Filadelfia | 5 semestrales, 2017-01-01 a 2019-01-01 | 23,306 | 12,003 | — |
| Validación interna Filadelfia | 2019-01-01 (usuarios distintos a los de entrenamiento) | 1,170 | 1,170 | — |
| Prueba externa Tampa | 2019-01-01 | 3,734 | 3,734 | 1,519 (40.68%) |

El corte de 2019 evita la caída de actividad de 2020.

### 3.3 Preprocesamiento
Aplicado en el mismo orden a ambas ciudades con Python y Polars; los resultados se guardan en Parquet.

1. **Filtrado en cascada** con lectura perezosa y en streaming: negocios de la ciudad → sus reseñas → usuarios que aparecen en ellas.
2. **Negocios:** eliminación de duplicados por `business_id` y separación de categorías en lista (solo las categorías tienen faltantes, y no se usan en el modelo).
3. **Reseñas:** unificación de espacios, conversión de fechas, eliminación de duplicados por `review_id`, descarte de reseñas de menos de 15 caracteres y conservación solo de las escritas en inglés (`py3langid`).
4. **Usuarios:** conversión de la fecha de registro y descarte de usuarios con menos de 3 reseñas históricas.
5. **Sincronización de integridad:** sin registros huérfanos, claves duplicadas ni claves nulas.
6. **Sentimiento:** puntaje compuesto de VADER (−1 a +1) y estrellas esperadas de `nlptown/bert-base-multilingual-uncased-sentiment`. Como el sentimiento está muy ligado a las estrellas, se usa el **residuo** frente al valor esperado según las estrellas, calculado solo con las 708,977 reseñas de Filadelfia anteriores al 1 de enero de 2019.
7. **Control de fuga de información:** se excluyen los campos acumulados del perfil (votos, fans, calificación promedio, estatus elite, fecha de registro). Una prueba de invarianza confirma que alterar datos posteriores al corte no cambia ninguna variable.

### 3.4 Variables (19 comunes)

| Grupo | Variables |
| :--- | :--- |
| Cadencia y actividad | `n_resenas_obs`, `n_meses_obs`, `dias_activo_obs`, `recencia_dias_obs`, `intervalo_medio_resenas_dias_obs`, `cadencia_mensual_obs` |
| Exploración e historial | `n_negocios_obs`, `ratio_negocios_unicos_obs`, `n_resenas_previas`, `antiguedad_primera_resena_dias`, `ratio_obs_vs_total` |
| Calificación en estrellas | `stars_media_obs`, `stars_std_obs`, `stars_min_obs`, `stars_max_obs`, `stars_primera_obs`, `stars_ultima_obs`, `stars_delta_obs`, `pendiente_stars_obs` |
| Solo M2 (12 VADER) | `vader_media_obs`, `vader_std_obs`, `vader_min_obs`, `vader_max_obs`, `vader_primera_obs`, `vader_ultima_obs`, `vader_delta_obs`, `vader_pendiente_obs`, `vader_residuo_medio_obs`, `vader_residuo_pendiente_obs`, `vader_residuo_ultimo_obs`, `vader_residuo_abs_medio_obs` |
| Solo M3 (12 BERT) | Las mismas construcciones con prefijo `bert_` (p. ej. `bert_media_obs`, `bert_residuo_medio_obs`) sobre las estrellas esperadas por BERT |

El diccionario completo de columnas (rol, tipo y descripción) está en `data/processed/modelo/metadata_features.json`.

Todas se calculan a partir de `user_id`, `business_id`, `stars`, `date` y `text` de las reseñas.

### 3.5 Modelos
XGBoost (`binary:logistic`, método `hist`), hiperparámetros elegidos con búsqueda aleatoria de 100 combinaciones:

| Modelo | Variables | Hiperparámetros |
| :--- | :--- | :--- |
| **M0** | Logística L2 (C = 1) con recencia y número de reseñas | Referencia lineal, variables estandarizadas |
| **M1** | 19 comunes | 200 árboles, profundidad 4, tasa 0.03, submuestreo 0.7, columnas 1.0, peso mínimo de hoja 3, gamma 0.2, L2 1.0 |
| **M2** | 19 + 12 VADER | Igual que M1 |
| **M3** | 19 + 12 BERT | 200 árboles, profundidad 3, tasa 0.03, submuestreo 0.7, columnas 1.0, peso mínimo de hoja 10, gamma 2.0, L2 2.0 |

El modelo final, **MODELO-100**, se reajustó con el 100% de las observaciones de entrenamiento.

**Descartado respecto a la Fase 2:**
* Pérdida cuantílica (Koenker y Hallock, 2001): no entrega probabilidades calibradas.
* Variables de sesiones basadas en BG-NBD (Fader et al., 2005): ganancia de +0.00013 de ROC-AUC en validación cruzada, por debajo del umbral pre-fijado de +0.005.
* Meta-modelo de apilamiento: sin mejora significativa y peor puntaje de Brier.
* Recalibración isotónica: empeoró el Brier fuera de pliegue en 0.00057.

### 3.6 Evaluación
* **Validación cruzada** de 5 pliegues estratificada y agrupada por usuario (`StratifiedGroupKFold`, semilla 42): ningún usuario aparece a la vez en entrenamiento y validación.
* **Métricas:** ROC-AUC (primaria), PR-AUC (precisión promedio) y Brier.
* **Calibración:** regresión logística de Cox, calibración global y ECE en 10 deciles, con intervalos de Wilson.
* **Contrastes:** bootstrap pareado por usuario con 2,000 réplicas; corrección de Holm en los dos contrastes primarios de sentimiento.
* **Niveles de riesgo:** umbrales fijos **0.296023** y **0.519761** (percentiles 30 y 70 de las predicciones fuera de pliegue de Filadelfia).
* **Tampa:** limpiada y puntuada con el mismo procedimiento, sin usar etiquetas; ningún parámetro de escalado, promedio de sentimiento ni umbral se calculó con ella. El modelo final se evaluó oficialmente sobre Tampa **una sola vez** bajo un protocolo pre-registrado ([preregistro_tampa_v2.json](preregistro_tampa_v2.json)).
* **Prueba externa, pero no estrictamente ciega:** una fase exploratoria previa evaluó modelos monocorte preliminares en Tampa, y el diseño multicorte, la selección final de variables y los hiperparámetros se definieron después de esa fase (con datos de Filadelfia). También hubo consultas diagnósticas posteriores sin modificar ningún modelo.
* **Solapamiento:** se excluyeron 10 usuarios elegibles en ambas ciudades en el corte de 2019; aun así, 9 de los 3,734 usuarios de Tampa aparecen en cortes anteriores del entrenamiento.
* **Control con etiquetas permutadas:** ROC-AUC medio de 0.5061 en 20 repeticiones.

---

## 4. Resultados

### 4.1 Métricas de los modelos (Tabla 2 del paper)

| Modelo y conjunto | ROC-AUC | IC 95% ROC-AUC | PR-AUC | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| M0 logística, Filadelfia | 0.6916 | no calculado | 0.5644 | 0.2161 | no calculado |
| **M1 multicorte, Filadelfia** | **0.7455** | 0.7168 a 0.7726 | 0.6445 | 0.1981 | 0.0276 |
| M0 logística, Tampa | 0.7021 | no calculado | 0.5731 | 0.2137 | no calculado |
| M1 monocorte exploratorio, Tampa | 0.7295 | 0.7138 a 0.7452 | 0.6252 | 0.2046 | 0.0306 |
| **M1 multicorte, Tampa** | **0.7355** | 0.7205 a 0.7513 | 0.6336 | 0.2021 | 0.0151 |
| M2 con VADER, Tampa | 0.7353 | 0.7198 a 0.7512 | 0.6322 | 0.2021 | 0.0196 |
| M3 con BERT, Tampa | 0.7366 | 0.7214 a 0.7525 | 0.6357 | 0.2017 | 0.0188 |

Filadelfia: 1,170 usuarios de validación; Tampa: 3,734 usuarios. ECE con 10 deciles. La caída de M1 al cambiar de ciudad es de 0.0100. Sin los 9 usuarios compartidos con Filadelfia, el ROC-AUC de M1 en Tampa es 0.7351.

### 4.2 Diferencias pareadas de ROC-AUC (Tabla 3 del paper)

| Contraste | Diferencia | IC 95% | Valor p | Conjunto |
| :--- | :---: | :---: | :---: | :--- |
| M2 − M1, aporte de VADER | −0.0002 | −0.0025 a +0.0020 (Holm) | 0.8440 | Tampa |
| M3 − M1, aporte de BERT | +0.0011 | −0.0014 a +0.0035 (Holm) | 0.3300 | Tampa |
| Multicorte − monocorte con iguales hiperparámetros | +0.0063 | −0.0034 a +0.0162 | 0.1800 | Filadelfia |
| Multicorte − monocorte con iguales hiperparámetros | +0.0052 | −0.0004 a +0.0108 | 0.0760 | Tampa |
| Multicorte − monocorte exploratorio | +0.0005 | −0.0087 a +0.0101 | 0.9040 | Filadelfia |
| Multicorte − monocorte exploratorio | +0.0060 | +0.0007 a +0.0115 | 0.0240 | Tampa |

Bootstrap pareado por usuario con 2,000 réplicas. Los monocortes se entrenaron solo con las 4,621 filas del corte de 2019 y las mismas 19 variables; el "monocorte exploratorio" usa los hiperparámetros de la fase exploratoria. En los contrastes de sentimiento, el intervalo ajustado por Holm es al 97.5% para M3 y al 95% para M2; los valores p no están ajustados.

### 4.3 Calibración de M1 en Tampa
Sin recalibrar: pendiente **1.0257** (IC 95%: 0.9375–1.1265), intercepto −0.0663, calibración global −0.0712 y ECE de **1.51 pp**. La probabilidad media predicha fue 42.13% frente a una tasa observada de 40.68% (sobreestimación de 1.45 puntos). Los deciles siguen la diagonal; las mayores desviaciones están en el decil 5 (+4.17 pp) y el decil 9 (+3.07 pp).

![Figura 1. Calibración por deciles de M1 en Tampa](figura1.png)

*Figura 1. Calibración por deciles de M1 en Tampa, con intervalos de Wilson al 95% y N = 3,734.*

### 4.4 Niveles de riesgo y priorización en Tampa

| Nivel de riesgo | % de la cohorte | Tasa de fuga observada |
| :--- | :---: | :---: |
| Bajo (< 0.296023) | 26.89% | 14.64% |
| Medio | 40.14% | 40.03% |
| Alto (> 0.519761) | 32.97% | 62.71% (1.542 × tasa base) |

![Figura 2. Tasa de fuga observada por nivel de riesgo de M1 en Tampa](figura2.png)

*Figura 2. Tasa de fuga observada por nivel de riesgo de M1 en Tampa, con umbrales de 0.296023 y 0.519761 e intervalos de Wilson al 95%.*

| Capacidad de intervención | Usuarios | Precisión | IC Wilson 95% | Sensibilidad | Lift |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Top 10% | 374 | **74.06%** | 69.39% a 78.25% | 18.24% | 1.821 |
| Top 20% | 747 | **66.93%** | — | 32.92% | — |
| Top 30% | 1,121 | **63.16%** | — | 46.61% | — |

### 4.5 Interpretación del modelo (SHAP)
Valores SHAP de MODELO-100 M1 calculados con TreeSHAP (Lundberg et al., 2020), incorporado en XGBoost. Es un análisis diagnóstico posterior a la evaluación oficial y no modifica ningún modelo ([scripts/33_shap_m1.py](scripts/33_shap_m1.py), resultados en [resultados_shap_m1.json](resultados_shap_m1.json)).

* Los meses con reseñas (`n_meses_obs`, 27.66%) y la recencia (`recencia_dias_obs`, 27.53%) concentran el 55.19% de la contribución en Tampa.
* Por grupos: cadencia y actividad 64.56%, exploración e historial 28.92% y calificación en estrellas 6.52%.
* En la validación de Filadelfia el orden de las 19 variables es idéntico (grupos: 63.78%, 30.05% y 6.17%).
* Como algunas variables de actividad están correlacionadas, el reparto entre ellas es aproximado; conviene leer la suma por grupo. SHAP describe el funcionamiento del modelo, no efectos causales.

![Figura 3. Contribución media absoluta SHAP de cada variable de M1 en Tampa](figura3.png)

*Figura 3. Contribución media absoluta SHAP de cada variable de M1 en Tampa, como porcentaje del total, con N = 3,734; los tonos indican el grupo de variables.*

---

## 5. Discusión y conclusiones

* **Respuesta a la pregunta:** la actividad del usuario permite anticipar su abandono con una discriminación moderada (ROC-AUC 0.7355 en una ciudad no usada en el entrenamiento), pero la evolución del sentimiento de sus reseñas no mejora esa anticipación de forma detectable.
* **Comparación con la literatura:** el resultado contrasta con De Caigny et al. (2020), Coussement y Van den Poel (2008) y Vo et al. (2021), donde el texto sí mejoró la predicción de churn. Una explicación posible, no contrastada aquí, es que en Yelp cada reseña ya trae una calificación en estrellas que resume su sentimiento.
* **Transferencia entre ciudades:** un clasificador entrenado para distinguir Filadelfia de Tampa con las 19 variables alcanzó un ROC-AUC de 0.5746, lo que indica un desvío pequeño entre poblaciones, coherente con la caída de 0.0100 y con la calibración conservada.

### Limitaciones
* Tampa no es un conjunto virgen: se usó en una fase exploratoria previa y en consultas diagnósticas posteriores.
* El modelo solo aplica a usuarios de actividad regular (3.05% de los usuarios limpios de Tampa).
* La fuga es local: el 24.42% de los usuarios etiquetados como fuga en Tampa siguió publicando en otras ciudades durante la ventana de predicción.
* BERT trunca los textos a 256 tokens; el 13.74% de una muestra de 5,000 reseñas de Tampa superó ese límite.
* La probabilidad media sobreestima la tasa de Tampa en 1.45 puntos. Las bandas de 200 réplicas bootstrap (semiamplitud media de 3.72 puntos) miden estabilidad del modelo, no un intervalo para el desenlace de un usuario.
* Solo se probaron un par de ciudades y un corte de prueba; el protocolo se fechó antes de la evaluación pero se versionó en git después de ella.
* Elegir los hiperparámetros con todo el entrenamiento, en lugar de dentro de cada pliegue, infló el ROC-AUC fuera de pliegue en 0.0010.

### Trabajo futuro y recomendaciones
* Validar en otras ciudades y cortes posteriores, recalibrar por ciudad y probar representaciones del texto por aspectos o emociones, así como plataformas sin calificación en estrellas.
* Dirigir las campañas de retención al 10% o 20% de usuarios con mayor probabilidad (precisión de 74.06% y 66.93%).
* En plataformas con calificación en estrellas, omitir el cálculo de sentimiento en el modelo de producción: su costo no se traduce en mejor predicción.

---

## 6. Estructura del repositorio

```text
├── data/                                    # Datos locales (ignorado en git)
│   ├── yelp_academic_dataset_*.json         # JSON originales de Yelp (business, review, user)
│   └── processed/                           # Parquet filtrados por ciudad
│       ├── limpio/                          # Tablas depuradas y sincronizadas
│       ├── sentimiento/                     # Reseñas con puntajes VADER y BERT
│       └── modelo/                          # Datasets de entrenamiento/prueba y resultados
│           ├── dataset_entrenamiento_multicorte_philadelphia.parquet
│           ├── dataset_prueba_tampa.parquet
│           ├── modelos_entrenados/          # M0, M1, M2, M3 y MODELO-100 (modelo_100_m1/m2/m3.json)
│           └── predicciones_bootstrap_validacion_200.parquet
├── limpieza/                                # Limpieza y consistencia relacional
│   ├── config_limpieza.py
│   ├── limpiar_negocios.py
│   ├── limpiar_resenas.py                   # Longitud mínima e idioma (py3langid)
│   ├── limpiar_usuarios.py
│   ├── sincronizar_integridad.py
│   └── ejecutar_limpieza.py                 # Orquestador
├── sentimiento/                             # Puntajes de sentimiento
│   ├── config_sentimiento.py
│   ├── puntaje_vader.py
│   ├── puntaje_bert.py                      # nlptown/bert-base-multilingual-uncased-sentiment
│   └── calcular_sentimiento.py              # Orquestador
├── modelo/                                  # Etiquetado e ingeniería de variables
│   ├── config_modelo.py                     # Ventanas y criterios temporales
│   ├── etiquetar.py                         # Ventanas disjuntas, elegibilidad y etiqueta
│   ├── caracteristicas.py                   # Variables sin fuga de información
│   ├── generar_dataset.py                   # Construcción de tablas de modelado
│   ├── test_etiquetar.py
│   └── test_caracteristicas.py
├── scripts/                                 # Experimentos y auditorías numerados (01 a 33)
│   ├── 09_fase_b_evaluacion_tampa.py        # Evaluación pre-registrada en Tampa
│   ├── 17_experimento_monocorte_vs_multicorte.py
│   ├── 22_... a 32_...                      # Auditorías de hashes, linaje, fuga y cifras del paper
│   └── 33_shap_m1.py                        # Interpretación SHAP de M1 (Figura 3)
├── documentos/                              # Borradores, reportes y anexos
│   ├── pre_paper.md
│   ├── anexo_erratas_pre_paper.md
│   ├── reporte_final.md
│   ├── reporte_tampa.md
│   └── reporte_faseA2.md
├── figura1.png                              # Figura 1 del paper (calibración por deciles)
├── figura2.png                              # Figura 2 del paper (niveles de riesgo)
├── figura3.png                              # Figura 3 del paper (importancia SHAP)
├── resultados_shap_m1.json                  # Valores SHAP de M1 en Tampa y en la validación de Filadelfia
├── preregistro_tampa_v2.json                # Protocolo pre-registrado para Tampa
├── config.py                                # Configuración de la extracción inicial
├── filter_business.py / filter_reviews.py / filter_users.py
├── run_pipeline.py                          # Orquestador de la extracción inicial
└── requirements.txt
```

El paper final (`GRUPO_2_FASE_3_Paper.docx`) y el cuaderno de análisis (`GRUPO_2_FASE_3_Analisis.ipynb`) se entregan en `Entrega_notebook/`, carpeta que no se versiona.

---

## 7. Instalación y reproducción

### Requisitos
* Python 3.11 o superior.
* 16 GB de RAM recomendados para procesar en streaming los JSON de Yelp.

### Entorno
```bash
git clone https://github.com/Daniel-JP10/yelp-churn-sentimiento.git
cd yelp-churn-sentimiento

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### Datos de entrada
Descargar el Yelp Open Dataset y colocar estos tres archivos directamente en `data/` (rutas definidas en [config.py](config.py)):

```text
data/yelp_academic_dataset_business.json
data/yelp_academic_dataset_review.json
data/yelp_academic_dataset_user.json
```

### Pipeline
```bash
# 1. Filtrado inicial de JSON a Parquet (Filadelfia y Tampa)
python run_pipeline.py

# 2. Limpieza, filtro de idioma y sincronización de integridad
python limpieza/ejecutar_limpieza.py

# 3. Puntajes de sentimiento (VADER y BERT)
python sentimiento/calcular_sentimiento.py

# 4. Datasets de modelado con control de fuga temporal
python -m modelo.generar_dataset

# 5. Pruebas sintéticas
python -m modelo.test_etiquetar
python -m modelo.test_caracteristicas

# 6. Evaluación pre-registrada en Tampa (M1, M2, M3, bootstrap y niveles de riesgo)
python scripts/09_fase_b_evaluacion_tampa.py

# 7. Interpretación SHAP de M1 (Figura 3 y resultados_shap_m1.json)
python scripts/33_shap_m1.py
```

* El modelo BERT se puede cambiar con la variable de entorno `MODELO_BERT`; la longitud máxima de tokens (256) está en [sentimiento/config_sentimiento.py](sentimiento/config_sentimiento.py).
* **Ruta absoluta en scripts:** los scripts `01` a `07`, `09`, `29` y `30` de [scripts/](scripts/) fijan `RAIZ` a la ruta local del proyecto (`c:/Proyectos personales/...`). Si se clona en otra ubicación, hay que ajustar esa línea antes de ejecutarlos.

### Uso del modelo como alerta
`MODELO-100` M1 se guarda en formato nativo de XGBoost sin nombres de variables, así que las columnas deben entrar **en este orden exacto** (el mismo de `scripts/09_fase_b_evaluacion_tampa.py`):

```python
import polars as pl
import xgboost as xgb

COLS_M1 = [
    "n_resenas_obs", "n_meses_obs", "n_negocios_obs",
    "stars_media_obs", "stars_std_obs", "stars_min_obs", "stars_max_obs",
    "stars_primera_obs", "stars_ultima_obs", "pendiente_stars_obs",
    "stars_delta_obs", "dias_activo_obs", "recencia_dias_obs",
    "n_resenas_previas", "antiguedad_primera_resena_dias",
    "intervalo_medio_resenas_dias_obs", "cadencia_mensual_obs",
    "ratio_negocios_unicos_obs", "ratio_obs_vs_total",
]

modelo = xgb.XGBClassifier()
modelo.load_model("data/processed/modelo/modelos_entrenados/modelo_100_m1.json")

df = pl.read_parquet("data/processed/modelo/dataset_prueba_tampa.parquet")
prob = modelo.predict_proba(df.select(COLS_M1).to_numpy())[:, 1]

# Umbrales congelados (percentiles 30 y 70 de las predicciones OOF de Filadelfia)
nivel = ["bajo" if p < 0.296023 else "alto" if p > 0.519761 else "medio" for p in prob]
```

---

## 8. Documentos asociados

Los documentos de [documentos/](documentos/) son de soporte: borradores, reportes intermedios y anexos que registran el proceso de la investigación. La versión de referencia es el paper publicado en Zenodo (sección 11); ante cualquier diferencia de cifras o redacción, prevalece el paper.

* Borrador del paper: [documentos/pre_paper.md](documentos/pre_paper.md)
* Anexo de erratas y reconciliación: [documentos/anexo_erratas_pre_paper.md](documentos/anexo_erratas_pre_paper.md)
* Protocolo pre-registrado: [preregistro_tampa_v2.json](preregistro_tampa_v2.json) (SHA-256: `8a5398a4b228744478de5e051c90a7422b58c9e18a258cc6af7302afcdd5e2e6`)
* Reporte final: [documentos/reporte_final.md](documentos/reporte_final.md)
* Reporte de Tampa: [documentos/reporte_tampa.md](documentos/reporte_tampa.md)

---

## 9. Licencia y uso académico

Proyecto desarrollado con fines de investigación académica. El preprint publicado en Zenodo y el contenido de este repositorio se distribuyen bajo la licencia [Creative Commons Atribución 4.0 Internacional (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/deed.es): se permite copiar, redistribuir y adaptar el material para cualquier fin, siempre que se cite a los autores (ver la sección 11). Copyright (C) 2026 Daniel Andrés Jiménez Povea y Josué Morelo Castro.

El Yelp Open Dataset no se incluye en este repositorio y su uso está sujeto a los términos de licencia de Yelp Inc.

---

## 10. Declaración de uso de inteligencia artificial

En este proyecto se usaron herramientas de inteligencia artificial únicamente como guía y apoyo en la escritura del código: Gemini (Google), a través del entorno Antigravity, y Claude (Anthropic), a través de Claude Code. Por eso algunos scripts conservan rutas locales de esas herramientas (por ejemplo, `.gemini/antigravity-ide/...`), que corresponden a archivos de trabajo temporales y no son necesarias para reproducir los resultados. El diseño de la investigación, las decisiones metodológicas, la verificación del código y de las cifras, la interpretación de los resultados y la redacción del paper son responsabilidad de los autores.

---

## 11. Cómo citar

Si usas este trabajo, cítalo así:

**APA 7:**

> Jiménez Povea, D. A., y Morelo Castro, J. (2026). *Predicción del abandono de usuarios de Yelp mediante XGBoost y sentimiento en Filadelfia y Tampa* [Preprint]. Zenodo. https://doi.org/10.5281/zenodo.24734854

**BibTeX:**

```bibtex
@misc{jimenezpovea2026abandono,
  author    = {Jiménez Povea, Daniel Andrés and Morelo Castro, Josué},
  title     = {Predicción del abandono de usuarios de Yelp mediante XGBoost y sentimiento en Filadelfia y Tampa},
  year      = {2026},
  publisher = {Zenodo},
  note      = {Preprint},
  doi       = {10.5281/zenodo.24734854},
  url       = {https://doi.org/10.5281/zenodo.24734854}
}
```
