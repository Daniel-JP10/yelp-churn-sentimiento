"""
Pruebas sinteticas para el modulo de caracteristicas.
Verifica que las metricas matematicas (pendientes, deltas, recencia, agregaciones)
se calculen exactamente segun lo formulado y sin nulos.
"""

from datetime import date
import polars as pl

from modelo.caracteristicas import (
    extraer_caracteristicas_observacion,
    extraer_caracteristicas_historial,
    construir_tabla_modelo,
)
from modelo.etiquetar import obtener_limites_temporales


def test_extraccion_caracteristicas_sintetico():
    limites = obtener_limites_temporales(corte=date(2019, 1, 1), meses_obs=12, meses_pred=12)

    # Creamos un usuario que empeora con el tiempo:
    # 2018-01-15: stars=5, bert=5.0, vader=0.9
    # 2018-06-15: stars=3, bert=3.0, vader=0.0
    # 2018-11-15: stars=1, bert=1.0, vader=-0.8
    #
    # Y otro usuario que mejora con el tiempo:
    # 2018-02-01: stars=1, bert=1.0, vader=-0.5
    # 2018-05-01: stars=3, bert=3.0, vader=0.2
    # 2018-08-01: stars=5, bert=5.0, vader=0.8
    resenas = [
        # u_empeora
        {"user_id": "u_empeora", "review_id": "r1", "business_id": "b1", "fecha": "2018-01-15", "stars": 5.0, "useful": 2, "texto": "excelente", "idioma": "en", "puntaje_vader": 0.9, "estrellas_bert": 5.0, "confianza_bert": 0.95},
        {"user_id": "u_empeora", "review_id": "r2", "business_id": "b2", "fecha": "2018-06-15", "stars": 3.0, "useful": 0, "texto": "regular", "idioma": "en", "puntaje_vader": 0.0, "estrellas_bert": 3.0, "confianza_bert": 0.80},
        {"user_id": "u_empeora", "review_id": "r3", "business_id": "b3", "fecha": "2018-11-15", "stars": 1.0, "useful": 1, "texto": "terrible", "idioma": "en", "puntaje_vader": -0.8, "estrellas_bert": 1.0, "confianza_bert": 0.99},
        # u_mejora
        {"user_id": "u_mejora", "review_id": "r4", "business_id": "b1", "fecha": "2018-02-01", "stars": 1.0, "useful": 0, "texto": "malo", "idioma": "en", "puntaje_vader": -0.5, "estrellas_bert": 1.0, "confianza_bert": 0.90},
        {"user_id": "u_mejora", "review_id": "r5", "business_id": "b2", "fecha": "2018-05-01", "stars": 3.0, "useful": 1, "texto": "ok", "idioma": "en", "puntaje_vader": 0.2, "estrellas_bert": 3.0, "confianza_bert": 0.85},
        {"user_id": "u_mejora", "review_id": "r6", "business_id": "b1", "fecha": "2018-08-01", "stars": 5.0, "useful": 3, "texto": "increible", "idioma": "en", "puntaje_vader": 0.8, "estrellas_bert": 5.0, "confianza_bert": 0.92},
        # Actividad previa a obs para u_empeora
        {"user_id": "u_empeora", "review_id": "r0", "business_id": "b0", "fecha": "2016-04-10", "stars": 4.0, "useful": 5, "texto": "antiguo", "idioma": "en", "puntaje_vader": 0.5, "estrellas_bert": 4.0, "confianza_bert": 0.88},
    ]
    df_resenas = pl.DataFrame(resenas).with_columns(pl.col("fecha").str.to_date("%Y-%m-%d"))

    users = [
        {"user_id": "u_empeora", "fecha_registro": "2015-01-01"},
        {"user_id": "u_mejora", "fecha_registro": "2017-06-01"},
    ]
    df_users = pl.DataFrame(users).with_columns(pl.col("fecha_registro").str.to_date("%Y-%m-%d"))

    # Construir tabla
    tabla = construir_tabla_modelo(df_resenas, df_users, limites, es_entrenamiento=True)

    assert len(tabla) == 2, f"Se esperaban 2 usuarios, se obtuvieron {len(tabla)}"
    
    # Verificar que no hay nulos
    nulos = tabla.null_count().to_dicts()[0]
    cols_nulas = [k for k, v in nulos.items() if v > 0]
    assert len(cols_nulas) == 0, f"Columnas con nulos encontradas: {cols_nulas}"

    # Convertir a dict para inspeccion individual
    rows = {row["user_id"]: row for row in tabla.iter_rows(named=True)}

    # Verificar u_empeora
    u_emp = rows["u_empeora"]
    assert u_emp["pendiente_stars_obs"] < 0, f"La pendiente de estrellas debe ser negativa, fue {u_emp['pendiente_stars_obs']}"
    assert u_emp["pendiente_bert_obs"] < 0, f"La pendiente de BERT debe ser negativa, fue {u_emp['pendiente_bert_obs']}"
    assert u_emp["pendiente_vader_obs"] < 0, f"La pendiente de VADER debe ser negativa, fue {u_emp['pendiente_vader_obs']}"
    assert u_emp["stars_delta_obs"] == -4.0, f"Delta estrellas esperado -4, obtenido {u_emp['stars_delta_obs']}"
    assert u_emp["n_resenas_previas"] == 1, f"Resenas previas esperadas 1, obtenido {u_emp['n_resenas_previas']}"
    assert u_emp["n_negocios_obs"] == 3, f"Negocios unicos esperados 3, obtenido {u_emp['n_negocios_obs']}"

    # Verificar u_mejora
    u_mej = rows["u_mejora"]
    assert u_mej["pendiente_stars_obs"] > 0, f"La pendiente de estrellas debe ser positiva, fue {u_mej['pendiente_stars_obs']}"
    assert u_mej["pendiente_bert_obs"] > 0, f"La pendiente de BERT debe ser positiva, fue {u_mej['pendiente_bert_obs']}"
    assert u_mej["pendiente_vader_obs"] > 0, f"La pendiente de VADER debe ser positiva, fue {u_mej['pendiente_vader_obs']}"
    assert u_mej["stars_delta_obs"] == 4.0, f"Delta estrellas esperado +4, obtenido {u_mej['stars_delta_obs']}"
    assert u_mej["n_resenas_previas"] == 0, f"Resenas previas esperadas 0, obtenido {u_mej['n_resenas_previas']}"
    assert u_mej["n_negocios_obs"] == 2, f"Negocios unicos esperados 2 (b1 visitado 2 veces), obtenido {u_mej['n_negocios_obs']}"

    print("Todas las pruebas unitarias de caracteristicas pasaron exitosamente.")


if __name__ == "__main__":
    test_extraccion_caracteristicas_sintetico()
