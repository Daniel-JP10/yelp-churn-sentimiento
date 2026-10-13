# Sistema de Alerta Temprana para Predicción de Fuga de Clientes

**Evidencia empírica sobre modelado multicorte, neutralidad del sentimiento textual y transferencia geográfica de calibración en el Yelp Open Dataset.**

*Autores: Daniel Andrés Jiménez Povea (`dpovea@utb.edu.co`) y Josué Morelo Castro (`Jomorelo@utb.edu.co`)*  
*Grupo 2 — Analítica y Minería de Datos — Universidad Tecnológica de Bolívar (2026)*

---

## 1. Resumen Ejecutivo y Storytelling del Proyecto

### El Problema: El Abandono Silencioso en Plataformas No Contractuales
En plataformas de contenido generado por usuarios (UGC) como Yelp, TripAdvisor o redes comunitarias, los clientes no firman contratos ni emiten notificaciones formales de cancelación. El abandono (*churn*) ocurre en silencio: un usuario simplemente deja de publicar reseñas y recomendaciones. Detectar la deserción una vez consumada una inactividad prolongada resulta tardío e inútil para fines de negocio; la intervención preventiva requiere identificar la probabilidad de abandono mientras el usuario aún interactúa activamente.

### La Hipótesis Inicial frente a la Evidencia Empírica
Al inicio de esta investigación, y en consonancia con la literatura reciente en procesamiento de lenguaje natural (NLP) y marketing relacional, se planteó como hipótesis central que el tono afectivo del texto de las reseñas (medido mediante modelos léxicos como VADER o representaciones densas con Transformers como BERT) anticiparía el abandono con una precisión superior a la de los datos conductuales estructurados. Asimismo, se contemplaba que modelos complejos de apilamiento (*Stacking*) o regresiones cuantílicas asimétricas superarían a los clasificadores basados en árboles.

Tras una exhaustiva agenda experimental gobernada por pre-registro inmutable y evaluación ciega en un dominio foráneo (Tampa, FL, con 3,734 usuarios independientes), los datos arrojaron una conclusión científica contundente: **el principio de parsimonia superó a la complejidad metodológica en todas las dimensiones evaluadas**.

1. **Neutralidad del sentimiento textual:** La inclusión de características evolutivas de sentimiento extraídas por VADER o BERT no aportó ganancia discriminativa estadísticamente detectable sobre el espacio parsimonioso de 19 variables comunes de cadencia y estrellas históricas ($\Delta \text{ROC-AUC} \in [-0.0025, +0.0035]$; contrastes ajustados por Bonferroni-Holm con $p = 0.8440$ y $p = 0.3300$). En este dominio, la calificación explícita en estrellas y la recencia absorben por completo la señal que el texto intenta capturar, permitiendo a los sistemas en producción prescindir del costoso cómputo de inferencia de Transformers.
2. **Cuantificación real del beneficio multicorte:** Frente a un modelo tradicional entrenado sobre un único corte temporal, el esquema longitudinal de 5 cortes semestrales (23,306 observaciones de 12,003 usuarios) aportó una mejora modesta pero consistente de $+0.0063$ de ROC-AUC en validación interna ($p = 0.1800$) y $+0.0060$ en prueba externa, reduciendo la varianza del Brier Score en $-0.0028$ y $-0.0025$ puntos respectivamente.
3. **Transferencia geográfica de calibración:** Sin necesidad de recalibración, el modelo parsimonioso XGBoost (`MODELO-100` M1) retuvo en Tampa propiedades de calibración sobresalientes, con pendiente logística $\beta = 1.0257$ (IC 95%: [0.9375, 1.1265]), calibration-in-the-large $\text{CITL} = -0.0712$ y un Expected Calibration Error ($\text{ECE}$) de apenas $1.51$ puntos porcentuales ($0.0151$).
4. **Retorno operativo en retención:** En el decil de mayor riesgo poblacional (Top 10%), el sistema alcanza una precisión del 74.06% (Lift de 1.821 frente a la tasa base del 40.68%), permitiendo focalizar de manera óptima los presupuestos de retención preventiva.

---

## 2. Higiene Temporal y Formulación Metodológica

### 2.1 Definición Operativa de Fuga (Cero Fuga Temporal)
Para garantizar la estricta ausencia de fuga prospectiva de información (*data leakage*), la línea de tiempo de cada usuario se divide en dos ventanas disjuntas alrededor de una fecha de corte fija ($T_{\text{corte}}$):

* **Ventana de observación:** $[T_{\text{corte}} - 12\text{ meses}, T_{\text{corte}}]$. Todas las variables explicativas se extraen exclusivamente a partir de las reseñas publicadas dentro de este intervalo.
* **Ventana de predicción (etiquetado):** $(T_{\text{corte}}, T_{\text{corte}} + 12\text{ meses}]$.
* **Criterio de elegibilidad:** Usuario con actividad regular en observación ($\ge 3$ reseñas en $\ge 2$ meses distintos).
* **Etiqueta binaria de fuga ($y$):**
  $$y_i = \begin{cases} 1 & \text{si el usuario no publica ninguna reseña en la ventana de predicción} \\ 0 & \text{si el usuario publica al menos 1 reseña en la ventana de predicción} \end{cases}$$

### 2.2 Diseño Multicorte Longitudinal
En lugar de depender de un único corte anual expuesto a contingencias estacionales, se construyó un esquema multicorte semestral en Filadelfia que abarca 5 fechas:
$$T_{\text{corte}} \in \{\text{2017-01-01}, \text{2017-07-01}, \text{2018-01-01}, \text{2018-07-01}, \text{2019-01-01}\}$$
Esto acumuló 23,306 observaciones de entrenamiento correspondientes a 12,003 usuarios únicos.

### 2.3 Partición Anidada Agrupada por Usuario (`StratifiedGroupKFold`)
Dado que un mismo usuario puede aparecer en múltiples cortes semestrales a lo largo de los años, una partición aleatoria estándar provocaría fuga transversal por identidad. Se implementó una validación cruzada anidada agrupada por `user_id`:
* **Bucle exterior:** 5 pliegues agrupados mediante `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` con `groups = user_id`. Todas las observaciones de un usuario dado quedaron estrictamente confinadas al pliegue de entrenamiento o al de validación fuera de pliegue (OOF).
* **Ajuste de modelos exteriores:** Cada modelo exterior se ajustó única y exclusivamente sobre las filas de su pliegue de entrenamiento (`train_out_idx`), garantizando predicciones OOF puras sobre los datos de prueba no vistos (`test_out_idx`).

---

## 3. Espacio Parsimonioso de Variables

El protocolo experimental redujo el espacio de características de 43 a **19 variables comunes**, descartando 11 variables complejas de sesiones y apilamiento por no superar el umbral fijado de mejora ($\Delta \text{CV} = +0.00013$ frente al umbral $+0.005$):

1. **Cadencia y actividad temporal (6 variables):**
   * `n_resenas_obs`: Número total de reseñas en la ventana de observación.
   * `n_meses_obs`: Número de meses calendario con actividad en observación.
   * `dias_activo_obs`: Días transcurridos entre la primera y la última reseña de observación.
   * `recencia_dias_obs`: Días desde la última reseña de observación hasta $T_{\text{corte}}$.
   * `intervalo_medio_resenas_dias_obs`: Tiempo promedio en días entre reseñas sucesivas.
   * `cadencia_mensual_obs`: Ratio de reseñas por mes activo.
2. **Exploración comercial e historial previo (5 variables):**
   * `n_negocios_obs`: Número de negocios distintos evaluados.
   * `ratio_negocios_unicos_obs`: Diversificación de visitas (`n_negocios_obs / n_resenas_obs`).
   * `n_resenas_previas`: Reseñas históricas previas al inicio de la ventana de observación.
   * `antiguedad_primera_resena_dias`: Días desde la primera reseña histórica del usuario hasta $T_{\text{corte}}$.
   * `ratio_obs_vs_total`: Proporción de la actividad del usuario concentrada en la ventana actual.
3. **Dinámica de satisfacción y estrellas (8 variables):**
   * `stars_media_obs`, `stars_std_obs`, `stars_min_obs`, `stars_max_obs`: Distribución de calificaciones.
   * `stars_primera_obs`, `stars_ultima_obs`: Puntos de inicio y fin en la ventana.
   * `stars_delta_obs`: Variación neta (`stars_ultima_obs - stars_primera_obs`).
   * `pendiente_stars_obs`: Pendiente de regresión lineal de las estrellas frente al tiempo.

---

## 4. Tabla Oficial de Resultados Canónicos

Las siguientes cifras representan los resultados definitivos, auditados y replicables del proyecto utilizando `MODELO-100` M1 (congelado en `data/processed/modelo/modelos_entrenados/modelo_100_m1.json`):

### 4.1 Métricas Globales de Discriminación y Error Probabilístico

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

### 4.2 Tabla Oficial de Calibración por Deciles de M1 en Tampa (N = 3,734)

| Decil | n | Fugas Observadas | Tasa Real Observada | IC Wilson 95% Tasa Real | Probabilidad Media Predicha | Error Absoluto con Signo (pp) | Error Relativo con Signo (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1** | 374 | 21 | 5.61% | [3.70%, 8.44%] | 6.66% | +1.05 pp | +18.72% |
| **D2** | 373 | 59 | 15.82% | [12.43%, 19.92%] | 18.38% | +2.56 pp | +16.18% |
| **D3** | 373 | 104 | 27.88% | [23.53%, 32.69%] | 27.94% | +0.06 pp | +0.22% |
| **D4** | 374 | 126 | 33.69% | [29.09%, 38.60%] | 35.79% | +2.10 pp | +6.23% |
| **D5** | 373 | 140 | 37.53% | [32.78%, 42.54%] | 41.70% | +4.17 pp | +11.11% |
| **D6** | 373 | 169 | 45.31% | [40.35%, 50.36%] | 46.44% | +1.13 pp | +2.49% |
| **D7** | 374 | 192 | 51.34% | [46.31%, 56.33%] | 51.02% | -0.32 pp | -0.62% |
| **D8** | 373 | 208 | 55.76% | [50.71%, 60.69%] | 56.13% | +0.37 pp | +0.66% |
| **D9** | 373 | 223 | 59.79% | [54.76%, 64.62%] | 62.86% | +3.07 pp | +5.13% |
| **D10** | 374 | 277 | 74.06% | [69.39%, 78.25%] | 74.39% | +0.33 pp | +0.45% |
| **Total / Ponderado** | **3,734** | **1,519** | **40.68%** | — | **42.13%** | **Media: +1.45 pp** | — |

* **Consistencia matemática con matrices de confusión:**
  * Decil D10: 277 fugas $\equiv$ True Positives del corte Top 10% ($k = 374$).
  * Deciles D10 + D9: $277 + 223 = 500$ fugas $\equiv$ True Positives del corte Top 20% ($k = 747$).
  * Deciles D10 + D9 + D8: $277 + 223 + 208 = 708$ fugas $\equiv$ True Positives del corte Top 30% ($k = 1,121$).
* **Expected Calibration Error (ECE):** **1.51 pp** ($0.015148$).

### 4.3 Estratificación Operativa por Capacidad de Intervención (Top-k% en Tampa)

| Esfuerzo de Campaña | k Clientes | Umbral Probabilidad | TP | FP | FN | TN | Precisión | IC Wilson 95% | Recall | Lift Poblacional |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top 10%** | 374 | 0.6697 | 277 | 97 | 1,242 | 2,118 | **74.06%** | [69.39%, 78.25%] | 18.24% | **1.821** |
| **Top 20%** | 747 | 0.5927 | 500 | 247 | 1,019 | 1,968 | **66.93%** | [63.48%, 70.21%] | 32.92% | **1.645** |
| **Top 30%** | 1,121 | 0.5326 | 708 | 413 | 811 | 1,802 | **63.16%** | [60.29%, 65.93%] | 46.61% | **1.553** |

---

## 5. Estructura del Repositorio y Artefactos

```text
├── data/                                    # Almacenamiento local de datos (ignorado en git)
│   ├── raw/                                 # JSONs originales de Yelp
│   └── processed/                           # Parquets procesados y artefactos
│       ├── limpio/                          # Tablas depuradas y sincronizadas
│       ├── sentimiento/                     # Reseñas con scoring VADER y BERT
│       └── modelo/                          # Datasets finales de entrenamiento y prueba
│           ├── dataset_entrenamiento_philadelphia.parquet
│           ├── dataset_prueba_tampa.parquet
│           ├── modelos_entrenados/          # Modelos serializados (MODELO-100 M1, M2, M3)
│           └── predicciones_bootstrap_validacion_200.parquet
├── limpieza/                                # Filtrado, limpieza y consistencia relacional
│   ├── config_limpieza.py                   # Parámetros y umbrales de limpieza
│   ├── limpiar_negocios.py                  # Normalización de categorías e inclusión
│   ├── limpiar_resenas.py                   # Filtrado por longitud e idioma (py3langid)
│   ├── limpiar_usuarios.py                  # Filtrado por umbral de reseñas históricas
│   ├── sincronizar_integridad.py            # Consistencia mutua entre usuarios y reseñas
│   └── ejecutar_limpieza.py                 # Orquestador del módulo de limpieza
├── sentimiento/                             # Extracción de sentimiento (NLP)
│   ├── config_sentimiento.py                # Configuración de modelos y rutas
│   ├── puntaje_vader.py                     # Extracción léxica de polaridad
│   ├── puntaje_bert.py                      # Inferencia por batches con Transformer multilingüe
│   └── calcular_sentimiento.py              # Orquestador de scoring de sentimiento
├── modelo/                                  # Formulación, etiquetado e ingeniería de variables
│   ├── __init__.py                          # Interfaz del paquete
│   ├── config_modelo.py                     # Definición de ventanas y criterios temporales
│   ├── etiquetar.py                         # Ventanas disjuntas, elegibilidad y partición
│   ├── caracteristicas.py                   # Extracción parsimoniosa de variables sin leakage
│   ├── generar_dataset.py                   # Construcción de tablas de modelado
│   ├── test_etiquetar.py                    # Pruebas sintéticas de etiquetado
│   └── test_caracteristicas.py              # Pruebas sintéticas de extracción de variables
├── scripts/                                 # Registro inmutable de auditoría y ejecución (01 a 21)
│   ├── 01_fase_a_ejecucion_base.py          # Auditoría inicial y reconciliación de deciles
│   ├── ...                                  # Scripts de diagnóstico, calibración y evaluación
│   ├── 09_fase_b_evaluacion_tampa.py        # Evaluación ciega pre-registrada en Tampa
│   ├── 17_experimento_monocorte_vs_multicorte.py # Aislamiento del efecto multicorte
│   └── 21_actualizar_anexo_y_pre_paper.py   # Actualización de pre-paper y trazabilidad
├── documentos/                              # Documentos científicos y reportes de investigación
│   ├── pre_paper.md                         # Borrador formal del paper científico
│   ├── anexo_erratas_pre_paper.md           # Anexo técnico de trazabilidad y reconciliación
│   ├── reporte_final.md                     # Reporte exhaustivo de la investigación
│   ├── reporte_tampa.md                     # Evaluación completa en la ciudad de Tampa
│   └── reporte_faseA2.md                    # Diagnóstico de calibración e incertidumbre
├── preregistro_tampa_v2.json                # Protocolo inmutable pre-registrado para Tampa
├── config.py                                # Configuración de extracción cruda inicial
├── filter_business.py                       # Filtrado inicial de negocios desde JSON
├── filter_reviews.py                        # Filtrado inicial de reseñas desde JSON
├── filter_users.py                          # Filtrado inicial de usuarios desde JSON
├── run_pipeline.py                          # Orquestador de extracción inicial
├── requirements.txt                         # Dependencias completas del entorno
└── README.md                                # Documentación principal del proyecto
```

---

## 6. Instalación y Reproducción Local

### 6.1 Requisitos del Sistema
* Python 3.11 o superior.
* 16 GB de RAM recomendados para el procesamiento streaming de los JSONs originales de Yelp.

### 6.2 Configuración del Entorno Virtual
```bash
# Clonar el repositorio
git clone <url-del-repositorio>
cd "Proyecto Sistema de alertas para prediccion de fuga de clientes"

# Crear y activar entorno virtual
python -m venv .venv

# En Windows:
.venv\Scripts\activate
# En Linux / macOS:
source .venv/bin/activate

# Instalar dependencias requeridas
pip install -r requirements.txt
```

### 6.3 Ejecución del Pipeline de Extracción y Modelado
```bash
# 1. Ingesta y filtrado inicial de JSONs a Parquet (Filadelfia y Tampa)
python run_pipeline.py

# 2. Limpieza de texto, filtro de idioma y consistencia relacional
python limpieza/ejecutar_limpieza.py

# 3. Extracción de scores de sentimiento (VADER y BERT)
python sentimiento/calcular_sentimiento.py

# 4. Generación de datasets de modelado con higiene temporal
python -m modelo.generar_dataset

# 5. Ejecución de pruebas unitarias sintéticas
python -m modelo.test_etiquetar
```

---

## 7. Publicaciones y Reportes Asociados

* **Paper Científico (Borrador consolidado):** [documentos/pre_paper.md](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/documentos/pre_paper.md) (también accesible en la raíz como [pre_paper.md](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/pre_paper.md)).
* **Anexo Técnico de Erratas y Reconciliación:** [documentos/anexo_erratas_pre_paper.md](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/documentos/anexo_erratas_pre_paper.md).
* **Protocolo de Pre-registro Inmutable:** [preregistro_tampa_v2.json](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/preregistro_tampa_v2.json) (SHA-256: `8a5398a4da5be95781a7b48325a7a72661005ca773eb97738f65ff17b2b0e2e6`).
* **Reporte Final Exhaustivo:** [documentos/reporte_final.md](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/documentos/reporte_final.md).

---

## 8. Licencia y Uso Académico

Este proyecto ha sido desarrollado exclusivamente con propósitos de investigación académica y aplicada en minería de datos y analítica predictiva. Todos los derechos reservados por los autores.
