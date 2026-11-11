# Pre-Paper: Sistema de Alerta Temprana para Predicción de Fuga de Clientes (Yelp Open Dataset)
## Evidencia Empírica sobre el Modelado Multicorte, la Neutralidad del Sentimiento Textual y la Transferencia Geográfica de Calibración

**Autores:**  
Daniel Andrés Jiménez Povea  
Josué Morelo Castro

> **Nota: borrador preliminar, superado por el paper final (Fase 3).**
> Este documento es el borrador previo al paper *"Predicción del abandono de usuarios de Yelp mediante XGBoost y sentimiento en Filadelfia y Tampa"* (`GRUPO_2_FASE_3_Paper.docx`). Se conserva sin cambios en el cuerpo como registro histórico. Donde difiera, prevalecen el paper final y el [README](../README.md). Diferencias principales:
>
> | Afirmación en este borrador | Versión del paper final |
> | :--- | :--- |
> | Evaluación "ciega" en Tampa | Prueba externa pre-registrada, **pero no estrictamente ciega**: una fase exploratoria previa evaluó modelos monocorte en Tampa, y el diseño multicorte, la selección de variables y los hiperparámetros se definieron después de esa fase (con datos de Filadelfia). Además, 9 de los 3,734 usuarios de Tampa aparecen en cortes anteriores del entrenamiento. |
> | $\Delta \text{ROC-AUC} \in [-0.0025, +0.0035]$ como rango de efectos del sentimiento | Son dos contrastes separados: M2 − M1 (VADER) = −0.0002, IC Holm [−0.0025, +0.0020], p = 0.8440; M3 − M1 (BERT) = +0.0011, IC Holm [−0.0014, +0.0035], p = 0.3300. |
> | Ganancia multicorte "consistente" de +0.0063 (validación) y +0.0060 (prueba externa) | Con iguales hiperparámetros: +0.0063 en Filadelfia (p = 0.1800) y **+0.0052** en Tampa (p = 0.0760), sin distinguirse de cero. El +0.0060 en Tampa (p = 0.0240) es frente al monocorte previo, con los hiperparámetros de la fase exploratoria. |
> | ECE de M1 multicorte en validación Filadelfia = 0.0210 | 0.0276 (10 deciles) |
> | ECE de M1 monocorte previo en Tampa = 0.0195 | 0.0306 (10 deciles, con las columnas alineadas según `m1_xgboost_base_columnas.json`) |
> | "Bonferroni-Holm" | Corrección de Holm |
>
> Las cifras de M1, M2 y M3 en Tampa (ROC-AUC 0.7355, 0.7353 y 0.7366; ECE 0.0151, 0.0196 y 0.0188), la calibración (pendiente 1.0257, CITL −0.0712) y la priorización (Top 10%: 74.06%, lift 1.821) coinciden con el paper final.

---

### Resumen
La predicción de fuga de clientes (*churn*) en plataformas no contractuales de contenido generado por usuarios (UGC) presenta desafíos metodológicos derivados de la ausencia de una fecha explícita de cancelación, el riesgo de fuga de información temporal (*data leakage*) y la degradación del rendimiento al transferir modelos entre dominios geográficos. Este trabajo desarrolla un sistema de alerta temprana basado en árboles potenciados por gradiente (XGBoost) entrenado sobre el Yelp Open Dataset en la ciudad núcleo de Filadelfia (PA) mediante un esquema multicorte longitudinal de 5 cortes semestrales (23,306 observaciones de 12,003 usuarios únicos) y evaluado de forma ciega y pre-registrada sobre una prueba externa foránea en Tampa (FL, N = 3,734 usuarios únicos, 40.68% tasa de fuga). 

Los resultados empíricos arrojan cuatro hallazgos de relevancia para la literatura y la práctica aplicada de Machine Learning: (1) **Neutralidad del sentimiento textual:** La incorporación de características evolutivas de sentimiento extraídas tanto mediante léxicos computacionales (VADER) como modelos pre-entrenados basados en Transformers (BERT) no aportó una ganancia predictiva estadísticamente detectable sobre el espacio parsimonioso de 19 variables comunes de actividad y calificación histórica ($\Delta \text{ROC-AUC} \in [-0.0025, +0.0035]$, contrastes ajustados por Holm con $p = 0.8440$ y $p = 0.3300$); (2) **Cuantificación del beneficio multicorte:** Frente a un modelo monocorte análogo con idéntico protocolo y espacio de variables, el entrenamiento acumulativo multicorte generó una ganancia neta modesta pero consistente de $+0.0063$ en ROC-AUC ($p = 0.1800$) en validación interna y de $+0.0060$ en prueba externa, reduciendo el Brier Score en $-0.0028$ y $-0.0025$ puntos; (3) **Transferencia geográfica de calibración:** Sin aplicar recalibración ni ajuste de hiperparámetros, el modelo parsimonioso retuvo en Tampa una calibración probabilística sobresaliente, con pendiente logística $\beta = 1.0257$ (IC 95%: [0.9375, 1.1265]), calibration-in-the-large $\text{CITL} = -0.0712$ y un Expected Calibration Error ($\text{ECE}$) de apenas $1.51$ puntos porcentuales ($0.0151$); (4) **Parsimonia frente al sobreajuste metodológico:** La complejidad arquitectural derivada de modelos de apilamiento (*Stacking*), modelos estocásticos de sesiones (BG-NBD) y calibradores isotónicos no justificó su adopción, empeorando la calibración fuera de pliegue o colapsando la variabilidad de las predicciones en empates artificiales. El sistema final clasifica a la cohorte externa en tres niveles de riesgo pre-registrados, alcanzando en el decil de mayor riesgo una precisión del 74.06% (Lift de 1.821 frente a la tasa base).

**Palabras clave:** Churn prediction, plataformas no contractuales, diseño multicorte, árboles potenciados por gradiente (XGBoost), análisis de sentimiento, calibración probabilística, transferencia geográfica, pre-registro.

---

## 1. INTRODUCCIÓN Y REFORMULACIÓN DEL PROBLEMA

En plataformas digitales orientadas a reseñas y recomendaciones, la continuidad del servicio depende de la tasa de contribución activa de su comunidad. En entornos contractuales (servicios de suscripción como telecomunicaciones o SaaS), la fuga ocurre formalmente en el instante de cancelación; por el contrario, en plataformas no contractuales (como Yelp, TripAdvisor o redes sociales), el usuario simplemente cesa gradualmente de publicar reseñas sin emitir notificación formal. Detectar la fuga de manera reactiva una vez consumada la inactividad prolongada resulta inútil para fines de intervención preventiva.

En el informe preliminar de propuesta (*Word demo*, `Entrega_notebook/GRUPO_2_FASE_2_Paper.docx`), se plantearon dos hipótesis habituales en la literatura reciente de marketing analítico y procesamiento de lenguaje natural:
1. *Hipótesis del valor incremental del texto:* La evolución del tono afectivo en el texto de las reseñas (medido mediante modelos de sentimiento) anticiparía la insatisfacción y la fuga con mayor precisión que los datos conductuales estructurados (De Caigny et al., 2020).
2. *Hipótesis de la frontera flexible:* Una formulación basada en regresión cuantílica de pérdida asimétrica superaría a la probabilidad de clasificación estándar al definir los estratos de alerta temprana.

Tras una exhaustiva agenda experimental guiada por auditoría ciega y pre-registro inmutable ([preregistro_tampa_v2.json](file:///c:/Proyectos%20personales/Proyecto%20Sistema%20de%20alertas%20para%20prediccion%20de%20fuga%20de%20clientes/preregistro_tampa_v2.json)), este trabajo reformula de raíz dichas premisas a la luz de los datos reales, demostrando cómo el rigor en la higiene temporal y el apego al principio de parsimonia ofrecen una solución superior y metodológicamente más sólida.

---

## 2. DE LA PROPUESTA PRELIMINAR AL PAPER FINAL: MATRIZ DE TRANSFORMACIÓN CIENTÍFICA

El siguiente cuadro sintetiza qué cambió entre la entrega inicial enviada al evaluador (`GRUPO_2_FASE_2_Paper.docx`) y el estado consolidado de la investigación:

| Dimensión Metodológica | Propuesta Inicial (Demo Word) | Estado Final de la Investigación (Pre-Paper) | Fundamento Metodológico y Aporte Científico |
| :--- | :--- | :--- | :--- |
| **Definición de Fuga e Higiene Temporal** | Propuesta de corte único ($T_{\text{corte}} \in \{2019\text{-}01\text{-}01, 2019\text{-}06\text{-}01\}$) con $\Delta_{\text{obs}} = 12$ meses y $\Delta_{\text{pred}} = 6$ meses. Sin formulación de fugas de datos temporales. | Diseño longitudinal **multicorte con 5 cortes semestrales** (2017 a 2019), $\Delta_{\text{obs}} = 12$ meses y $\Delta_{\text{pred}} = 12$ meses. Partición anidada agrupada por `user_id`. | Resuelve el sesgo de estacionalidad de un corte estático y expande la muestra a 23,306 observaciones de entrenamiento, garantizando cero solapamiento de usuarios entre pliegues de validación. |
| **Rol del Análisis de Sentimiento** | Hipótesis central: el sentimiento evolutivo (VADER o RoBERTa) es el componente clave para anticipar el abandono. | **Falsación empírica demostrada:** Ni VADER ($\Delta = -0.0002$) ni BERT ($\Delta = +0.0011$) aportan ganancia estadística sobre las 19 variables comunes ($p = 0.84$ y $p = 0.33$). | Falsación empírica rigurosa: en este dominio, la señal de la calificación en estrellas y la cadencia histórica absorben completamente la varianza que el texto intenta capturar. |
| **Formulación del Algoritmo Predictivo** | Propuesta teórica de "XGBoost con pérdida cuantílica" para segmentar en tres cuantiles de riesgo (verde, amarillo, rojo). | **XGBoost directo (`MODELO-100`) con probabilidad cruda calibrada**, y corte poblacional mediante percentiles fijos pre-registrados ($\tau_{\text{bajo}}, \tau_{\text{alto}}$). | La regresión cuantílica no genera probabilidades calibradas. El modelo probabilístico crudo preserva la monotonía estricta de ordenamiento y permite cuantificar la calibración mediante Brier Score y descomposición de Murphy. |
| **Complejidad y Espacio de Variables** | Prevista la inclusión de múltiples métricas de votos (useful, cool, funny), estatus elite y sesiones BG-NBD (hasta 43 variables). | **Reducción parsimoniosa a 19 variables comunes.** Descarte de 11 variables de sesiones ($\Delta \text{CV} = +0.00013$ frente al umbral $+0.005$) y descarte de apilamiento (*Stacking*). | Demuestra que añadir complejidad arquitectural o variables de difícil ingeniería no supera el umbral de parsimonia y degrada la calibración del modelo en producción. |
| **Calibración Probabilística** | No considerada en el borrador inicial. | **Auditoría profunda de calibración:** Retiro formal de la regresión isotónica por empeorar el Brier OOF ($-0.00057$) y producir 1,100 empates; adopción de probabilidad cruda. | Muestra los peligros de la calibración isotónica evaluada sobre las mismas probabilidades de ajuste y prueba la robustez de la probabilidad cruda de árboles histograma. |
| **Evaluación de Generalización** | Mención cualitativa de evaluar sobre Tampa como ciudad externa. Sin datos ni métricas reportadas. | **Evaluación cuantitativa ciega y pre-registrada sobre N = 3,734 usuarios de Tampa**, ejecutada en una sola corrida con hashes inmutables congelados. | Provee evidencia real de transferencia entre ciudades foráneas: ROC-AUC = 0.7355, ECE = 1.51 pp, y precisión del 74.06% en el top 10% de mayor riesgo. |
| **Tratamiento de la Incertidumbre** | Idea preliminar de asociar cuantiles a bandas de confianza de usuario. | **Distinción formal entre incertidumbre epistémica y aleatoria:** 200 réplicas bootstrap empaquetadas (semiamplitud de 3.72 pp) y diagnóstico Venn-Abers. | Desmitifica la falsa creencia de que el remuestreo de entrenamiento mide la incertidumbre del desenlace de un individuo; mide estrictamente la estabilidad del estimador. |

---

## 3. METODOLOGÍA DEL SISTEMA DE ALERTA TEMPRANA

### 3.1 Higiene Temporal y Definición Operativa de Fuga
Sea $T_{\text{corte}}$ una fecha de corte fijada en el calendario. Para evitar la fuga retrospectiva de información (*temporal leakage*), la línea de tiempo de cada usuario se divide en dos ventanas disjuntas:
1. **Ventana de observación:** $[T_{\text{corte}} - \Delta_{\text{obs}}, T_{\text{corte}}]$, con $\Delta_{\text{obs}} = 12$ meses. Todas las características explicativas se extraen exclusivamente a partir de las reseñas publicadas dentro de este intervalo.
2. **Ventana de predicción (etiquetado):** $(T_{\text{corte}}, T_{\text{corte}} + \Delta_{\text{pred}}]$, con $\Delta_{\text{pred}} = 12$ meses.
   - **Condición de inclusión:** El usuario debe registrar actividad (al menos 1 reseña) en la ventana de observación.
   - **Etiqueta binaria de fuga ($y$):**
     $$y_i = \begin{cases} 1 & \text{si el usuario no publica ninguna reseña en } (T_{\text{corte}}, T_{\text{corte}} + \Delta_{\text{pred}}] \\ 0 & \text{si el usuario publica al menos 1 reseña en } (T_{\text{corte}}, T_{\text{corte}} + \Delta_{\text{pred}}] \end{cases}$$

### 3.2 Diseño Multicorte Longitudinal
En lugar de depender de un único corte susceptible a contingencias anuales o estacionales, se construyó un dataset multicorte semestral en la ciudad núcleo de Filadelfia que abarca 5 fechas de corte:
$$T_{\text{corte}} \in \{\text{2017-01-01}, \text{2017-07-01}, \text{2018-01-01}, \text{2018-07-01}, \text{2019-01-01}\}$$
Esto acumuló un total de 23,306 observaciones de entrenamiento correspondientes a 12,003 usuarios únicos. Para evitar sesgos prospectivos en el cálculo de variables de sentimiento, los valores esperados de sentimiento condicionados por estrellas se calcularon estrictamente con reseñas anteriores a cada fecha de corte.

### 3.3 Validación Cruzada Anidada Agrupada por Usuario (`StratifiedGroupKFold`)
Debido a que un mismo usuario puede aparecer en múltiples cortes temporales a lo largo de los años, una partición aleatoria convencional provocaría fuga transversal de datos (*data leakage* por identidad de usuario). Para garantizar independencia estricta:
- **Bucle exterior:** Se implementó un esquema de 5 pliegues agrupados mediante `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` asignando `groups = user_id`. Todas las observaciones de un usuario dado quedaron estrictamente confinadas al pliegue de entrenamiento o al de validación fuera de pliegue (OOF).
- **Ajuste y optimización de hiperparámetros:** La búsqueda de 100 combinaciones para XGBoost (`RandomizedSearchCV`) se ejecutó sobre la matriz de entrenamiento agrupando por `user_id`. Los modelos exteriores de cada pliegue se ajustaron exclusivamente sobre las filas de su pliegue de entrenamiento (`train_out_idx`), generando predicciones OOF puras sobre las observaciones no vistas (`test_out_idx`).

### 3.4 El Espacio Parsimonioso de 19 Variables Comunes
Frente a espacios sobredimensionados de 30 o 43 características, el protocolo de parsimonia retuvo el núcleo compacto de 19 variables comunes agrupadas en tres dimensiones:
1. **Cadencia y actividad temporal:** Número de reseñas (`n_resenas_obs`), número de meses activos (`n_meses_obs`), días entre primera y última reseña (`dias_activo_obs`), recencia en días respecto a $T_{\text{corte}}$ (`recencia_dias_obs`), intervalo medio entre reseñas (`intervalo_medio_resenas_dias_obs`), cadencia mensual (`cadencia_mensual_obs`).
2. **Exploración comercial e historial previo:** Número de negocios distintos visitados (`n_negocios_obs`), ratio de negocios únicos (`ratio_negocios_unicos_obs`), volumen de reseñas previas al inicio de la ventana (`n_resenas_previas`), antigüedad total de la primera reseña histórica (`antiguedad_primera_resena_dias`), ratio de reseñas en observación vs históricas (`ratio_obs_vs_total`).
3. **Calificaciones y dinámica de satisfacción:** Media (`stars_media_obs`), desviación estándar (`stars_std_obs`), mínimo (`stars_min_obs`), máximo (`stars_max_obs`), primera calificación (`stars_primera_obs`), última calificación (`stars_ultima_obs`), variación neta (`stars_delta_obs`) y pendiente de regresión temporal de estrellas (`pendiente_stars_obs`).

---

## 4. APORTES CIENTÍFICOS Y ARGUMENTOS FUERTES TRAS LA INVESTIGACIÓN

### Aporte 1: Falsación del Valor del Sentimiento en la Predicción de Churn en UGC
Existe una extendida asunción en la industria y en investigaciones preliminares de que el procesamiento de lenguaje natural (NLP) aporta una ventaja competitiva decisiva en modelos de churn. En plataformas de reseñas, sin embargo, el acto de calificar con estrellas es en sí mismo una cuantificación directa del sentimiento del consumidor.

Nuestra evaluación sobre las 3,734 observaciones de la prueba externa en Tampa, contrastada mediante 2,000 réplicas bootstrap pareadas por usuario y controlada formalmente mediante la corrección de Bonferroni-Holm para contrastes primarios, demuestra que:
- **M2 (19 Comunes + 12 VADER) vs M1 (19 Comunes):** $\Delta \text{ROC-AUC} = \mathbf{-0.0002}$ (IC ajustado Holm: $[-0.0025, +0.0020]$, $p = 0.8440$).
- **M3 (19 Comunes + 12 BERT) vs M1 (19 Comunes):** $\Delta \text{ROC-AUC} = \mathbf{+0.0011}$ (IC ajustado Holm: $[-0.0014, +0.0035]$, $p = 0.3300$).

En ambos contrastes, el intervalo de confianza ajustado contiene al cero. Las variables de sentimiento extraídas tanto por léxicos rápidos como por representaciones densas contextuales no ofrecen una ventaja discriminativa estadísticamente detectable frente a la dinámica conductual y el historial de estrellas. Este hallazgo negativo posee un valor aplicado mayúsculo: **permite a los equipos de producción desplegar modelos de churn con una fracción del costo computacional de inferencia, prescindiendo del cómputo intensivo de embeddings sobre texto no estructurado**.

### Aporte 2: Cuantificación Real del Beneficio Multicorte frente al Monocorte
Una de las preguntas fundamentales en el diseño de sistemas de aprendizaje temporal es si la acumulación longitudinal de múltiples cortes de observación genera un modelo superior a entrenar en un único corte temporal reciente.

Al aislar experimentalmente este factor manteniendo estrictamente constantes los hiperparámetros, el algoritmo y las 19 variables comunes:
- En la validación interna de Filadelfia ($N = 1,170$), el modelo multicorte (23,306 filas) superó al monocorte (4,621 filas) en **+0.0063 de ROC-AUC** (0.7455 vs 0.7393, IC 95%: $[-0.0034, +0.0162]$, $p = 0.1800$), con un incremento de **+0.0127 en PR-AUC** (0.6445 vs 0.6318) y una reducción de **-0.0028 en Brier Score** (0.1981 vs 0.2010).
- En la prueba externa de Tampa ($N = 3,734$), el modelo multicorte superó al baseline monocorte en **+0.0060 de ROC-AUC** (0.7355 vs 0.7295) y **+0.0084 en PR-AUC** (0.6336 vs 0.6252), reduciendo el Brier Score en **-0.0025**.

*Conclusión científica:* El beneficio del multicorte existe, es homogéneo entre dominios geográficos (+0.0063 y +0.0060 de ROC-AUC), pero es de magnitud modesta. El rendimiento del modelo viene dictado primariamente por la solidez intrínseca de las variables de recencia y frecuencia; el volumen adicional de datos multicorte estabiliza los parámetros y reduce la varianza de Brier, pero no altera radicalmente la frontera de separabilidad de clases.

### Aporte 3: Transferencia Geográfica y Preservación de la Calibración
Los modelos de aprendizaje automático aplicados a dominios espaciales suelen sufrir de desvío de covarianza (*covariate shift*) o desvío de concepto (*concept shift*). Al transferir el modelo entrenado en Filadelfia a Tampa (una ciudad no vista, con distinta composición de negocios y usuarios):
- **Discriminación primaria:** ROC-AUC de **0.7355** (IC 95%: [0.7205, 0.7513]), situándose de forma exacta en el intervalo esperado pre-registrado de [0.70, 0.76].
- **Calibración logística de Cox:** Intercepto $\alpha = -0.0663$ (IC 95%: [-0.1417, +0.0086]), pendiente $\beta = \mathbf{1.0257}$ (IC 95%: [0.9375, 1.1265]), calibration-in-the-large $\text{CITL} = -0.0712$.
- **Error empírico:** Expected Calibration Error $\text{ECE} = \mathbf{1.51 \text{ pp}}$ ($0.0151$). La probabilidad media predicha (42.13%) exhibió un leve error absoluto con signo de apenas **+1.45 pp** sobre la tasa real observada (40.68%).

Esto demuestra que un modelo XGBoost parsimonioso alimentado con probabilidades crudas retiene propiedades de fiabilidad probabilística excepcionales bajo transferencia geográfica, desmintiendo la creencia de que todo despliegue cross-domain exige recalibración obligatoria.

### Aporte 4: Desmitificación de la Incertidumbre Individual y Bandas Bootstrap
En la práctica clínica y de ingeniería existe con frecuencia la tentación de interpretar las bandas obtenidas por remuestreo de entrenamiento (bootstrap de modelos) como intervalos de confianza para el resultado individual de un paciente o cliente.

Nuestra auditoría formal clarifica este punto:
- En las 200 réplicas empaquetadas de `MODELO-100`, la semiamplitud media $[p_{90} - p_{10}]/2$ fue de **3.72 puntos porcentuales** (0.0372), con una desviación estándar media de **2.94 puntos porcentuales** (0.0294).
- Esta semiamplitud refleja exclusivamente la **incertidumbre epistémica** (cuánto fluctúa la función aprendida por el modelo ante variaciones en la muestra finita de entrenamiento).
- No constituye un intervalo de predicción para el desenlace individual de un usuario ($y_i \in \{0, 1\}$), el cual está sujeto a la incertidumbre aleatoria irreductible del proceso binomial de Bernoulli. Presentar una cobertura del 70% o 80% como validación de precisión individual constituye un error conceptual que este estudio rectifica y formaliza.

---

## 5. TABLA OFICIAL Y DEFINITIVA DE RESULTADOS

Para resolver cualquier divergencia histórica derivada de corridas exploratorias o refits preliminares, la siguiente tabla reúne las **cifras canónicas y oficiales** del proyecto, calculadas a partir de `MODELO-100` M1 (congelado en `modelo_100_m1.json`) y sus respectivos modelos sobre los conjuntos definitivos de datos:

### 5.1 Cifras Oficiales de Discriminación y Error Probabilístico

| Partición / Entorno | Modelo | Espacio de Variables | ROC-AUC | IC 95% ROC-AUC | PR-AUC | Brier Score | ECE (10 Deciles) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Validación Filadelfia**<br>*(Corte 2019, N = 1,170)* | **Monocorte 2019** | 19 Comunes (4,621 train) | **0.7393** | [0.7109, 0.7671] | **0.6318** | **0.2010** | — |
| | **`MODELO-100` M1 (Oficial)** | 19 Comunes (23,306 train) | **0.7455** | [0.7168, 0.7726] | **0.6445** | **0.1981** | **0.0210** |
| | *Ganancia Multicorte en Validación* | — | *+0.0063* | *[-0.0034, +0.0162]* | *+0.0127* | *-0.0028* | — |
| **Prueba Externa Tampa**<br>*(Corte 2019, N = 3,734)* | **M1 previo (Monocorte alineado)** | 19 Comunes (monocorte base) | **0.7295** | [0.7138, 0.7452] | **0.6252** | **0.2046** | **0.0195** |
| | **`MODELO-100` M1 (Primaria E10a)** | 19 Comunes (multicorte) | **0.7355** | [0.7205, 0.7513] | **0.6336** | **0.2021** | **0.0151** |
| | **`MODELO-100` M2** | 19 Comunes + 12 VADER | **0.7353** | [0.7198, 0.7512] | **0.6322** | **0.2021** | **0.0196** |
| | **`MODELO-100` M3** | 19 Comunes + 12 BERT | **0.7366** | [0.7214, 0.7525] | **0.6357** | **0.2017** | **0.0188** |
| | *Ganancia Multicorte en Tampa* | — | *+0.0060* | *—* | *+0.0084* | *-0.0025* | — |

---

### 5.2 Tabla Oficial de Calibración por Deciles de M1 en Tampa (Vector Canónico)
Población: N = 3,734 observaciones de Tampa. Partición en 10 deciles de igual tamaño ($n = 373 \text{ o } 374$) ordenada por la probabilidad continua cruda predicha de `MODELO-100` M1.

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

*Consistencia estricta de auditoría:*
- La acumulación de fugas en los deciles superiores coincide de forma exacta con los aciertos de las matrices de confusión:
  - Decil D10: **277 fugas** $\equiv$ True Positives del corte Top 10% ($k = 374$).
  - Deciles D10 + D9: $277 + 223 = \mathbf{500 \text{ fugas}}$ $\equiv$ True Positives del corte Top 20% ($k = 747$).
  - Deciles D10 + D9 + D8: $277 + 223 + 208 = \mathbf{708 \text{ fugas}}$ $\equiv$ True Positives del corte Top 30% ($k = 1,121$).
- La media ponderada de las probabilidades por decil coincide exactamente con el promedio global: **42.13%**.
- El ECE ponderado de la tabla reproduce el resumen global: **1.51 pp** ($0.015148$).

---

### 5.3 Segmentación Operativa y Matrices de Confusión en Tampa

#### Niveles de Riesgo Poblacionales con Umbrales Congelados ($\tau_{\text{bajo}} = 0.296023, \tau_{\text{alto}} = 0.519761$)

| Nivel de Alerta | Criterio de Corte | Usuarios (n) | % Cohorte Tampa | % Esperado Filadelfia | Fugas | Tasa de Fuga | IC Wilson 95% | Lift Poblacional |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bajo (Verde)** | $p < 0.296023$ | 1,004 | 26.89% | 28.97% (-2.08 pp) | 147 | **14.64%** | [12.59%, 16.96%] | **0.360** (IC: [0.310, 0.411]) |
| **Medio (Amarillo)**| $0.296023 \le p \le 0.519761$ | 1,499 | 40.14% | 39.49% (+0.65 pp) | 600 | **40.03%** | [37.57%, 42.53%] | **0.984** (IC: [0.936, 1.031]) |
| **Alto (Rojo)** | $p > 0.519761$ | 1,231 | 32.97% | 31.54% (+1.43 pp) | 772 | **62.71%** | [59.98%, 65.37%] | **1.542** (IC: [1.483, 1.601]) |
| **Total** | — | **3,734** | **100.00%** | **100.00%** | **1,519** | **40.68%** | — | **1.000** |

#### Priorización Operativa por Capacidad de Intervención (Top-k%)

| Esfuerzo de Campaña | k Usuarios | Umbral $p$ | TP | FP | FN | TN | Precisión | IC Wilson 95% | Sensibilidad (Recall) | Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top 10%** | 374 | 0.6697 | 277 | 97 | 1,242 | 2,118 | **74.06%** | [69.39%, 78.25%] | 18.24% | **1.821** |
| **Top 20%** | 747 | 0.5927 | 500 | 247 | 1,019 | 1,968 | **66.93%** | [63.48%, 70.21%] | 32.92% | **1.645** |
| **Top 30%** | 1,121 | 0.5326 | 708 | 413 | 811 | 1,802 | **63.16%** | [60.29%, 65.93%] | 46.61% | **1.553** |

---

## 6. DISCUSIÓN Y SECCIÓN OBLIGATORIA: QUÉ NO SE PUEDE CONCLUIR

En apego a la honestidad científica y a las restricciones pre-registradas del estudio, se establecen taxativamente las siguientes limitaciones:

1. **No se puede concluir que el modelo prediga con certeza la fuga individual.** El sistema genera probabilidades poblacionales calibradas que permiten estratificar cohortes y priorizar presupuestos de retención; no anticipa deterministamente la conducta futura de un individuo particular.
2. **No se puede concluir que el sentimiento (M2/M3) mejore o no el rendimiento general fuera de este dominio.** En el marco del Yelp Open Dataset con horizonte de 12 meses y agregación de estrellas históricas, las diferencias no fueron detectables tras la corrección de Holm ($\Delta \in [-0.0025, +0.0035]$); esto no descarta que en otros dominios con reseñas más ricas o plataformas de comercio electrónico sin sistema explícito de estrellas el NLP aporte señal complementaria.
3. **No se puede concluir que la calibración de Filadelfia se transfiera sin ningún desvío a Tampa.** Aunque la calibración cruda en Tampa fue sólida ($\beta = 1.0257$, $\text{ECE} = 1.51$ pp), la probabilidad media sobreestimó la tasa observada en +1.45 pp debido a pequeñas diferencias en la tasa base entre ciudades.
4. **No se puede concluir que las bandas midan probabilidad individual.** Las bandas bootstrap (semiamplitud de 3.72 pp) reflejan la estabilidad epistémica del estimador frente al muestreo de entrenamiento; no son intervalos de predicción para el desenlace de un cliente.
5. **No se puede concluir que el apilamiento o las 11 variables eliminadas carezcan de valor en otros contextos.** El descarte de las variables de sesiones y del meta-modelo de apilamiento se basó en el principio de parsimonia en Filadelfia ($\Delta \text{CV} = +0.00013$ frente al umbral $+0.005$); no prejuzga su potencial utilidad en infraestructuras con datos de navegación en tiempo real.

---

## 7. CONCLUSIONES PARA LA PRÁCTICA DE MACHINE LEARNING

1. **La parsimonia supera a la complejidad prematura:** Un conjunto compacto de 19 variables de actividad y dinámica de estrellas con XGBoost directo superó a ensambles complejos, calibradores isotónicos y modelos de lenguaje pesados, preservando calibración y velocidad de cómputo.
2. **El diseño multicorte aporta robustez, pero no milagros:** Acumular cortes semestrales estabiliza el modelo frente a contingencias estacionales (+0.0063 de AUC en validación interna, +0.0060 en prueba foránea), lo que justifica su adopción en arquitecturas de producción donde la consistencia temporal sea prioritaria.
3. **El pre-registro ciego previene el sobreajuste metodológico:** Establecer de forma inmutable los hiperparámetros, umbrales y reglas de contraste antes de consultar el conjunto foráneo garantizó que las conclusiones sobre Tampa representen una evaluación pura de generalización, libre de p-hacking o adaptaciones *ad hoc*.

---

### Referencias Bibliográficas
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD international conference on knowledge discovery and data mining* (pp. 785–794). ACM.
- De Caigny, A., Coussement, K., De Bock, K. W., & Lessmann, S. (2020). Incorporating textual information in customer churn prediction models based on a convolutional neural network. *International Journal of Forecasting*, 36(4), 1563–1578.
- Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters*, 27(8), 861–874.
- Hutto, C. J., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. In *Proceedings of the eighth international AAAI conference on weblogs and social media*, 8(1), 216–225.
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data (TKDD)*, 6(4), 1–21.
- Koenker, R., & Hallock, K. F. (2001). Quantile regression. *Journal of Economic Perspectives*, 15(4), 143–156.
- Murphy, A. H. (1973). A new vector partition of the probability score. *Journal of Applied Meteorology and Climatology*, 12(4), 595–600.
- Reichheld, F. F., & Sasser, W. E. (1990). Zero defections: Quality comes to services. *Harvard Business Review*, 68(5), 105–111.
- Yelp Inc. (2022). Yelp Open Dataset. https://www.yelp.com/dataset
