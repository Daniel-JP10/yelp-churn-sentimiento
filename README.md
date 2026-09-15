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
| Ciudad núcleo | Filadelfia, la de mayor volumen de negocios y reseñas del dataset |
| Ciudad de prueba externa | En definición entre Tampa y Nashville |
| Propósito de la segunda ciudad | Evaluar generalización a un mercado distinto |
| Etiqueta de churn | Sin actividad durante la ventana de predicción, tras historial regular en la ventana de observación |

<details>
<summary><strong>Ver definición completa de la etiqueta de churn</strong></summary>

Un usuario se etiqueta como en fuga si, tras una ventana de observación con actividad regular, no vuelve a generar reseñas durante una ventana de predicción posterior. Esta separación temporal estricta evita fuga de información del futuro hacia el modelo.

</details>

---

##  Metodología

1.  **Preprocesamiento** — Muestreo estadístico y limpieza del volumen de datos con Python y Polars.
2.  **NLP y sentimiento** — Cálculo de un score de sentimiento por reseña.
3.  **Feature engineering** — Métricas por usuario, incluyendo velocidad de caída en estrellas y frecuencia de comentarios.
4.  **Modelado** — XGBoost en su variante de regresión cuantílica, con rango de confianza sobre el riesgo en vez de una etiqueta binaria.
5.  **Evaluación** — Matrices de confusión, curvas ROC, precisión y recall sobre Filadelfia.
6.  **Generalización** — Validación adicional sobre la ciudad de prueba externa.
7.  **Despliegue** — Aplicación web con inferencia en vivo.

---

##  Arquitectura del proyecto

<details>
<summary><strong>Ver estructura de carpetas</strong></summary>

├── data/
│ ├── raw/ # Datos originales del Yelp Open Dataset
│ └── processed/ # Datos muestreados y limpios
├── notebooks/ # Exploración y prototipado
├── src/
│ ├── preprocessing/ # Carga y limpieza con Polars
│ ├── nlp/ # Cálculo de scores de sentimiento
│ ├── features/ # Ingeniería de características por usuario
│ ├── models/ # Entrenamiento y serialización de XGBoost
│ └── evaluation/ # Métricas y validación de generalización
├── app/
│ ├── backend/ # API de inferencia
│ └── frontend/ # Interfaz web
├── docs/ # Documentación y propuesta del proyecto
├── requirements.txt
└── README.md

</details>

---

##  Stack tecnológico

| Capa | Tecnología |
|---|---|
| Procesamiento de datos | Python, Polars |
| Análisis de sentimiento | Por definir |
| Modelado | XGBoost |
| Evaluación | Scikit-learn |
| Aplicación web | Por definir |
| Control de versiones | Git y GitHub |

---

##  Instalación y ejecución local

```bash
git clone <url-del-repo>
cd <nombre-del-repo>
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

##  Roadmap

- [x] Definición operativa de churn y ventanas temporales
- [x] Selección de ciudad núcleo y ciudad de prueba
- [x] Selección del modelo
- [ ] Preprocesamiento y muestreo del dataset
- [ ] Cálculo de scores de sentimiento
- [ ] Ingeniería de características
- [ ] Entrenamiento y evaluación del modelo
- [ ] Evaluación de generalización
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
