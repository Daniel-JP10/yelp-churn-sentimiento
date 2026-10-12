<div align="center">

#  Sistema de Alerta Temprana de Fuga de Clientes

### Predicción de churn en Yelp combinando actividad de usuario y análisis de sentimiento

![Status](https://img.shields.io/badge/estado-en%20desarrollo-yellow?style=for-the-badge)
![Python](https://img.shields.io/badge/python-3.11-blue?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/modelo-XGBoost-red?style=for-the-badge)
![License](https://img.shields.io/badge/licencia-privada-lightgrey?style=for-the-badge)

</div>

---

##  Descripción general

Los enfoques tradicionales de predicción de churn se fijan casi exclusivamente en variables numéricas básicas, como la frecuencia de actividad o el tiempo desde la última interacción. Este proyecto va un paso más allá: mide cómo cambia el tono emocional de las reseñas de un usuario a lo largo del tiempo y lo combina con su patrón de actividad, para construir un indicador dinámico de insatisfacción que anticipe el abandono antes de que ocurra.

> Retener a un usuario activo cuesta considerablemente menos que atraer a uno nuevo. Detectar la frustración a tiempo permite intervenir antes de perderlo.

---

##  Tabla de contenido

- [Dataset](#-dataset)
- [Metodología](#-metodología)
- [Arquitectura del proyecto](#-arquitectura-del-proyecto)
- [Stack tecnológico](#-stack-tecnológico)
- [Instalación y ejecución local](#-instalación-y-ejecución-local)
- [Roadmap](#-roadmap)
- [Equipo](#-equipo)
- [Licencia](#-licencia)

---

##  Dataset

Se utiliza el **Yelp Open Dataset**, un dataset público con información de negocios, usuarios, reseñas y actividad, distribuido en formato JSON con fines educativos.

| Elemento | Detalle |
|---|---|
| Ciudad núcleo | Philadelphia (PA), entrenamiento y validación interna |
| Ciudad de prueba externa | Tampa (FL), evaluación de generalización geográfica |
| Propósito de la segunda ciudad | Evaluar transferibilidad a un mercado independiente |
| Etiqueta de churn | Sin reseñas en la ventana de predicción (12 meses), tras actividad regular en observación |

<details>
<summary><strong>Ver definición completa de la etiqueta de churn</strong></summary>

Un usuario se etiqueta como en fuga (`fuga = 1`) si, tras una ventana de observación de 12 meses con actividad regular ($\ge 3$ reseñas en $\ge 2$ meses distintos), no vuelve a generar reseñas durante una ventana de predicción posterior de 12 meses. Esta separación temporal estricta alrededor de la fecha de corte ($T_{corte} = \text{2019-01-01}$) evita la fuga de información (*data leakage*) hacia el modelo.

</details>

---

## 🔬 Metodología

1. **Preprocesamiento y limpieza** — Filtrado en cascada sobre los 8,82 GB de JSON de Yelp mediante lectura perezosa (*lazy*) y *streaming* con Polars, normalización y sincronización de integridad referencial.
2. **NLP y sentimiento** — Puntuación de sentimiento a nivel de reseña combinando un modelo léxico ligero (VADER) y un Transformer profundo multilingüe (BERT).
3. **Ingeniería de características** — Generación de 42 variables predictoras libres de *data leakage* (actividad RFM, caídas y deltas en estrellas, pendientes de sentimiento, divergencia texto vs calificación e historial previo).
4. **Modelado** — XGBoost con formulación cuantílica para categorizar el riesgo de deserción en rangos de confianza y niveles de alerta (bajo, medio, crítico).
5. **Evaluación y ablación** — Comparación sistemática entre modelos (*Solo Actividad* vs *Actividad + VADER* vs *Actividad + BERT*) mediante ROC-AUC, PR-AUC y Brier Score.
6. **Generalización** — Validación externa sobre Tampa sin usuarios solapados.
7. **Despliegue** — Aplicación web interactiva para inferencia en tiempo real.

---

## 📂 Arquitectura del proyecto

<details open>
<summary><strong>Estructura del repositorio</strong></summary>

```text
├── data/                   # Almacenamiento local de datos (ignorado en git)
│   ├── *.json              # Archivos originales de Yelp (business, review, user)
│   └── processed/          # Datos procesados en formato Parquet
│       ├── *.parquet       # Extracciones iniciales filtradas por ciudad
│       ├── limpio/         # Negocios, reseñas y usuarios limpios y sincronizados
│       ├── sentimiento/    # Reseñas con scoring de sentimiento (VADER y BERT)
│       └── modelo/         # Datasets finales de entrenamiento/prueba y metadatos
├── limpieza/               # Filtrado, limpieza y sincronización de integridad
│   ├── config_limpieza.py
│   ├── limpiar_negocios.py
│   ├── limpiar_resenas.py
│   ├── limpiar_usuarios.py
│   ├── sincronizar_integridad.py
│   └── ejecutar_limpieza.py
├── sentimiento/            # Scoring de sentimiento NLP (VADER y BERT)
│   ├── config_sentimiento.py
│   ├── puntaje_vader.py
│   ├── puntaje_bert.py
│   └── calcular_sentimiento.py
├── modelo/                 # Etiquetado, ingeniería de características y preparación
│   ├── __init__.py
│   ├── config_modelo.py
│   ├── etiquetar.py
│   ├── caracteristicas.py
│   ├── generar_dataset.py
│   ├── test_etiquetar.py
│   └── test_caracteristicas.py
├── config.py               # Configuración base global
├── filter_business.py      # Filtrado inicial de negocios
├── filter_reviews.py       # Filtrado inicial de reseñas
├── filter_users.py         # Filtrado inicial de usuarios
├── run_pipeline.py         # Orquestador del pipeline inicial
├── requirements.txt        # Dependencias del proyecto
└── README.md
```

</details>

---

## 🛠️ Stack tecnológico

| Capa | Tecnología |
|---|---|
| Procesamiento de datos | Python 3.11+, Polars |
| Análisis de sentimiento | VADER (`vaderSentiment`), BERT Multilingüe (`transformers`, `torch`) |
| Modelado | XGBoost |
| Evaluación | Scikit-learn |
| Aplicación web | Por definir |
| Control de versiones | Git y GitHub |

---

## 🚀 Instalación y ejecución local

```bash
git clone <url-del-repo>
cd <nombre-del-repo>
python -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 🗺️ Roadmap

- [x] Definición operativa de churn y ventanas temporales
- [x] Selección de ciudad núcleo (Philadelphia) y de prueba externa (Tampa)
- [x] Selección de algoritmo de modelado (XGBoost cuantílico)
- [x] Preprocesamiento, limpieza y sincronización de integridad referencial
- [x] Cálculo completo de scores de sentimiento (VADER y BERT)
- [x] Ingeniería de características sin data leakage (42 variables predictoras)
- [ ] Entrenamiento y evaluación del modelo (Estudio de ablación: Base, VADER, BERT)
- [ ] Evaluación de generalización geográfica sobre Tampa
- [ ] Desarrollo y despliegue de la aplicación web

---

##  Equipo

| Nombres | 
|---|
|Daniel andres Jimenez Povea |
|Josue Morelo Castro | 

---

##  Licencia

Todos los derechos reservados. Uso restringido al equipo del proyecto durante el desarrollo del curso.

</div>
