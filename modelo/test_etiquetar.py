"""
Pruebas con datos sinteticos para validar la logica de etiquetado y elegibilidad.
Verifica que las reglas temporales, de volumen, distribucion mensual y aislamiento
se cumplan sin excepciones ni casos borde fallidos.
"""

from datetime import date
import polars as pl

from modelo.etiquetar import (
    obtener_limites_temporales,
    identificar_usuarios_elegibles,
    calcular_etiqueta_fuga,
    asignar_particion,
)


def test_limites_temporales():
    limites = obtener_limites_temporales(corte=date(2019, 1, 1), meses_obs=12, meses_pred=12)
    assert limites["inicio_obs"] == date(2018, 1, 1)
    assert limites["fin_obs"] == date(2019, 1, 1)
    assert limites["inicio_pred"] == date(2019, 1, 1)
    assert limites["fin_pred"] == date(2020, 1, 1)


def test_elegibilidad_y_etiquetado_sintetico():
    limites = obtener_limites_temporales(corte=date(2019, 1, 1), meses_obs=12, meses_pred=12)

    # Creamos un dataset sintetico con casos de prueba muy especificos:
    # u_pocos: 2 resenas en 2018 (NO elegible por < 3 resenas)
    # u_rafaga: 3 resenas todas en mayo 2018 (NO elegible por < 2 meses)
    # u_retenido: 3 resenas en enero, marzo, julio 2018; 1 resena en junio 2019 (ELEGIBLE, fuga = 0)
    # u_fugado: 4 resenas en feb, abr, jun, oct 2018; 0 resenas en 2019 (ELEGIBLE, fuga = 1)
    # u_fuera_rango: 1 resena en 2017, 1 en enero 2019, 1 en 2020 (NO elegible en 2018)
    
    filas = [
        # u_pocos
        {"user_id": "u_pocos", "fecha": "2018-03-10"},
        {"user_id": "u_pocos", "fecha": "2018-06-15"},
        # u_rafaga (mismo mes)
        {"user_id": "u_rafaga", "fecha": "2018-05-01"},
        {"user_id": "u_rafaga", "fecha": "2018-05-10"},
        {"user_id": "u_rafaga", "fecha": "2018-05-20"},
        # u_retenido
        {"user_id": "u_retenido", "fecha": "2018-01-15"},
        {"user_id": "u_retenido", "fecha": "2018-03-20"},
        {"user_id": "u_retenido", "fecha": "2018-07-25"},
        {"user_id": "u_retenido", "fecha": "2019-06-10"},  # Actividad en pred
        # u_fugado
        {"user_id": "u_fugado", "fecha": "2018-02-14"},
        {"user_id": "u_fugado", "fecha": "2018-04-18"},
        {"user_id": "u_fugado", "fecha": "2018-06-22"},
        {"user_id": "u_fugado", "fecha": "2018-10-30"},
        {"user_id": "u_fugado", "fecha": "2020-03-01"},  # Actividad POST prediccion (no debe evitar fuga en 2019!)
        # u_fuera_rango
        {"user_id": "u_fuera_rango", "fecha": "2017-12-31"},
        {"user_id": "u_fuera_rango", "fecha": "2019-01-02"},
        {"user_id": "u_fuera_rango", "fecha": "2020-05-15"},
    ]
    df_resenas = pl.DataFrame(filas).with_columns(pl.col("fecha").str.to_date("%Y-%m-%d"))

    # 1. Probar elegibilidad
    elegibles = identificar_usuarios_elegibles(df_resenas, limites)
    elegibles_ids = sorted(elegibles["user_id"].to_list())
    assert elegibles_ids == ["u_fugado", "u_retenido"], f"Esperado ['u_fugado', 'u_retenido'], obtenido {elegibles_ids}"

    # 2. Probar etiquetas
    etiquetados = calcular_etiqueta_fuga(df_resenas, elegibles, limites)
    
    dict_fuga = dict(zip(etiquetados["user_id"].to_list(), etiquetados["fuga"].to_list()))
    dict_pred = dict(zip(etiquetados["user_id"].to_list(), etiquetados["n_resenas_pred"].to_list()))

    # u_retenido tuvo 1 resena en pred -> fuga = 0
    assert dict_fuga["u_retenido"] == 0
    assert dict_pred["u_retenido"] == 1

    # u_fugado tuvo 0 resenas en pred (su resena de 2020 no cuenta para 2019) -> fuga = 1
    assert dict_fuga["u_fugado"] == 1
    assert dict_pred["u_fugado"] == 0


def test_particion_determinista():
    df = pl.DataFrame({"user_id": [f"user_{i:04d}" for i in range(1000)]})
    split1 = asignar_particion(df, pct_entrenamiento=80, semilla=7)
    split2 = asignar_particion(df, pct_entrenamiento=80, semilla=7)

    assert split1.equals(split2), "La particion debe ser 100% determinista"
    
    conteo = split1["split"].value_counts().to_dicts()
    mapping = {c["split"]: c["count"] for c in conteo}
    pct_train = mapping["train"] / len(df)
    assert 0.75 <= pct_train <= 0.85, f"Porcentaje train {pct_train} fuera del rango esperado ~80%"


if __name__ == "__main__":
    test_limites_temporales()
    test_elegibilidad_y_etiquetado_sintetico()
    test_particion_determinista()
    print("Todas las pruebas sintéticas pasaron exitosamente.")
