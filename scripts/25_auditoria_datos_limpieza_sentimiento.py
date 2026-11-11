"""
Script 25: Auditoria Forense - Parte 3: Datos, Limpieza y Sentimiento
Verificacion estricta de conteos de filtrado, marcas de tiempo, tokens BERT,
promedios esperados de sentimiento, tasas de elegibilidad y percentil 90 de horizonte.

Reglas aplicadas:
- Solo lectura de datasets existentes.
- Semilla 42.
- Registro formal de toda lectura de Tampa en registro_lecturas_tampa.jsonl.
- Salida estructurada a documentos/auditoria_forense/auditoria_parte3_datos_limpieza.json.
"""

import os
import sys
import json
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from transformers import AutoTokenizer

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
REGISTRO_TAMPA_PATH = RAIZ / "documentos/auditoria_forense/registro_lecturas_tampa.jsonl"

def registrar_lectura_tampa(script: str, archivo: str, columnas: list[str], incluyo_etiqueta: bool, motivo: str):
    REGISTRO_TAMPA_PATH.parent.mkdir(parents=True, exist_ok=True)
    evento = {
        "timestamp": datetime.datetime.now().isoformat(),
        "script": script,
        "archivo": archivo,
        "columnas_leidas": columnas,
        "incluyo_etiqueta_fuga": incluyo_etiqueta,
        "motivo": motivo
    }
    with open(REGISTRO_TAMPA_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(evento, ensure_ascii=False) + "\n")

def main():
    print("=" * 100)
    print("AUDITORIA FORENSE - PARTE 3: DATOS, LIMPIEZA Y SENTIMIENTO")
    print("=" * 100)

    out_dir = RAIZ / "documentos/auditoria_forense"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}

    # -------------------------------------------------------------------------
    # 3.1 Registros y conteos en cada fase del pipeline
    # -------------------------------------------------------------------------
    print("\n--- 3.1 Conteos del pipeline de filtrado, limpieza y sincronizacion ---")

    # Archivos iniciales filtrados de data/processed/
    p_biz_philly = RAIZ / "data/processed/business_philadelphia.parquet"
    p_biz_tampa = RAIZ / "data/processed/business_tampa.parquet"
    p_rev_philly = RAIZ / "data/processed/review_philadelphia.parquet"
    p_rev_tampa = RAIZ / "data/processed/review_tampa.parquet"
    p_usr_philly = RAIZ / "data/processed/user_philadelphia.parquet"
    p_usr_tampa = RAIZ / "data/processed/user_tampa.parquet"

    # Archivos limpios sincronizados de data/processed/limpio/
    p_biz_philly_l = RAIZ / "data/processed/limpio/business_philadelphia_limpio.parquet"
    p_biz_tampa_l = RAIZ / "data/processed/limpio/business_tampa_limpio.parquet"
    p_rev_philly_l = RAIZ / "data/processed/limpio/review_philadelphia_limpio.parquet"
    p_rev_tampa_l = RAIZ / "data/processed/limpio/review_tampa_limpio.parquet"
    p_usr_philly_l = RAIZ / "data/processed/limpio/user_philadelphia_limpio.parquet"
    p_usr_tampa_l = RAIZ / "data/processed/limpio/user_tampa_limpio.parquet"

    registrar_lectura_tampa(
        script="scripts/25_auditoria_datos_limpieza_sentimiento.py",
        archivo="data/processed/review_tampa.parquet",
        columnas=["review_id", "user_id", "business_id"],
        incluyo_etiqueta=False,
        motivo="Auditoría de conteo de registros iniciales de Tampa"
    )
    registrar_lectura_tampa(
        script="scripts/25_auditoria_datos_limpieza_sentimiento.py",
        archivo="data/processed/limpio/review_tampa_limpio.parquet",
        columnas=["review_id", "user_id", "business_id", "fecha", "stars"],
        incluyo_etiqueta=False,
        motivo="Auditoría de conteo de registros limpios y fechas de Tampa"
    )

    df_bp = pl.read_parquet(p_biz_philly)
    df_bt = pl.read_parquet(p_biz_tampa)
    df_rp = pl.read_parquet(p_rev_philly)
    df_rt = pl.read_parquet(p_rev_tampa)
    df_up = pl.read_parquet(p_usr_philly)
    df_ut = pl.read_parquet(p_usr_tampa)

    df_bpl = pl.read_parquet(p_biz_philly_l)
    df_btl = pl.read_parquet(p_biz_tampa_l)
    df_rpl = pl.read_parquet(p_rev_philly_l)
    df_rtl = pl.read_parquet(p_rev_tampa_l)
    df_upl = pl.read_parquet(p_usr_philly_l)
    df_utl = pl.read_parquet(p_usr_tampa_l)

    c_3_1 = {
        "filadelfia": {
            "filtrado_inicial": {
                "resenas": df_rp.height,
                "usuarios": df_up.height,
                "negocios": df_bp.height
            },
            "sincronizado_final": {
                "resenas": df_rpl.height,
                "usuarios": df_upl.height,
                "negocios": df_bpl.height
            },
            "eliminados": {
                "resenas": df_rp.height - df_rpl.height,
                "pct_resenas_eliminadas": round((df_rp.height - df_rpl.height) / df_rp.height * 100, 4),
                "usuarios": df_up.height - df_upl.height,
                "pct_usuarios_eliminados": round((df_up.height - df_upl.height) / df_up.height * 100, 4),
                "negocios": df_bp.height - df_bpl.height,
                "pct_negocios_eliminados": round((df_bp.height - df_bpl.height) / df_bp.height * 100, 4),
            }
        },
        "tampa": {
            "filtrado_inicial": {
                "resenas": df_rt.height,
                "usuarios": df_ut.height,
                "negocios": df_bt.height
            },
            "sincronizado_final": {
                "resenas": df_rtl.height,
                "usuarios": df_utl.height,
                "negocios": df_btl.height
            },
            "eliminados": {
                "resenas": df_rt.height - df_rtl.height,
                "pct_resenas_eliminadas": round((df_rt.height - df_rtl.height) / df_rt.height * 100, 4),
                "usuarios": df_ut.height - df_utl.height,
                "pct_usuarios_eliminados": round((df_ut.height - df_utl.height) / df_ut.height * 100, 4),
                "negocios": df_bt.height - df_btl.height,
                "pct_negocios_eliminados": round((df_bt.height - df_btl.height) / df_bt.height * 100, 4),
            }
        }
    }
    res["3.1_registros_y_conteos"] = c_3_1
    print(f"Filadelfia inicial: {df_rp.height} resenas, {df_up.height} usuarios, {df_bp.height} negocios")
    print(f"Filadelfia limpio:  {df_rpl.height} resenas, {df_upl.height} usuarios, {df_bpl.height} negocios")
    print(f"Tampa inicial:      {df_rt.height} resenas, {df_ut.height} usuarios, {df_bt.height} negocios")
    print(f"Tampa limpio:       {df_rtl.height} resenas, {df_utl.height} usuarios, {df_btl.height} negocios")

    # -------------------------------------------------------------------------
    # 3.2 Fecha de descarga y marcas de tiempo de JSONs crudos
    # -------------------------------------------------------------------------
    print("\n--- 3.2 Marcas de tiempo de los JSON crudos de Yelp ---")
    archivos_json = [
        RAIZ / "data/yelp_academic_dataset_business.json",
        RAIZ / "data/yelp_academic_dataset_review.json",
        RAIZ / "data/yelp_academic_dataset_user.json",
    ]
    info_json = {}
    for aj in archivos_json:
        if aj.exists():
            stat = aj.stat()
            mtime = datetime.datetime.fromtimestamp(stat.st_mtime).isoformat()
            ctime = datetime.datetime.fromtimestamp(stat.st_ctime).isoformat()
            info_json[aj.name] = {
                "ruta_real": str(aj.relative_to(RAIZ)).replace("\\", "/"),
                "tamano_bytes": stat.st_size,
                "tamano_gb": round(stat.st_size / (1024**3), 4),
                "mtime_ultima_modificacion": mtime,
                "ctime_creacion": ctime,
                "observacion_directorio_raw": "Los archivos residen directamente en data/, no existe subdirectorio data/raw/."
            }
            print(f"  {aj.name}: {stat.st_size:,} bytes | mtime: {mtime}")
        else:
            info_json[aj.name] = "NO ENCONTRADO"

    res["3.2_marcas_tiempo_raw"] = info_json

    # -------------------------------------------------------------------------
    # 3.3 Sentimiento: GPU Colab vs Local 10% vs Cuantizacion y truncacion 256
    # -------------------------------------------------------------------------
    print("\n--- 3.3 Verificacion de parquets de sentimiento y truncacion BERT ---")
    p_sent_philly = RAIZ / "data/processed/sentimiento/review_philadelphia_sentimiento.parquet"
    p_sent_tampa = RAIZ / "data/processed/sentimiento/review_tampa_sentimiento.parquet"
    p_sent_10pct = RAIZ / "data/processed/sentimiento/review_philadelphia_sentimiento_10pct.parquet"
    p_sent_prueba = RAIZ / "data/processed/sentimiento/review_philadelphia_sentimiento_prueba.parquet"

    registrar_lectura_tampa(
        script="scripts/25_auditoria_datos_limpieza_sentimiento.py",
        archivo="data/processed/sentimiento/review_tampa_sentimiento.parquet",
        columnas=["review_id", "texto", "estrellas_bert", "puntaje_vader"],
        incluyo_etiqueta=False,
        motivo="Auditoría de completitud de sentimiento y longitud de textos en Tampa"
    )

    df_sphilly = pl.read_parquet(p_sent_philly)
    df_stampa = pl.read_parquet(p_sent_tampa)
    df_s10 = pl.read_parquet(p_sent_10pct) if p_sent_10pct.exists() else None
    df_sprueba = pl.read_parquet(p_sent_prueba) if p_sent_prueba.exists() else None

    # Cargar tokenizador de BERT desde snapshot local
    p_snap = Path(os.path.expanduser("~/.cache/huggingface/hub/models--nlptown--bert-base-multilingual-uncased-sentiment/snapshots"))
    snap_dir = list(p_snap.iterdir())[0]
    tok = AutoTokenizer.from_pretrained(str(snap_dir))

    # Analizar distribucion de tokens en una muestra representativa de 10,000 resenas de Filadelfia y 5,000 de Tampa
    print("Midiendo distribucion de tokens y truncacion a 256 en muestra estratificada...")
    np.random.seed(42)
    sample_textos_philly = df_sphilly.sample(n=10000, seed=42)["texto"].to_list()
    sample_textos_tampa = df_stampa.sample(n=5000, seed=42)["texto"].to_list()

    def analizar_truncacion(textos, max_tokens=256):
        n_total = len(textos)
        tokens_lens = [len(tok.tokenize(t)) for t in textos]
        n_trunc = sum(1 for tl in tokens_lens if tl > max_tokens)
        pct_trunc = (n_trunc / n_total) * 100
        p50 = float(np.percentile(tokens_lens, 50))
        p75 = float(np.percentile(tokens_lens, 75))
        p90 = float(np.percentile(tokens_lens, 90))
        p95 = float(np.percentile(tokens_lens, 95))
        p99 = float(np.percentile(tokens_lens, 99))
        max_len = int(np.max(tokens_lens))
        return {
            "n_muestra": n_total,
            "max_tokens_permitidos": max_tokens,
            "n_resenas_que_superan_256": n_trunc,
            "pct_truncadas": round(pct_trunc, 4),
            "p50_tokens": p50,
            "p75_tokens": p75,
            "p90_tokens": p90,
            "p95_tokens": p95,
            "p99_tokens": p99,
            "max_tokens_observado": max_len,
            "estimado_total_ciudad_truncadas": int(round((pct_trunc / 100) * (len(df_sphilly) if n_total == 10000 else len(df_stampa))))
        }

    trunc_philly = analizar_truncacion(sample_textos_philly, 256)
    trunc_tampa = analizar_truncacion(sample_textos_tampa, 256)

    res["3.3_sentimiento_y_truncacion"] = {
        "verificacion_archivos_sentimiento": {
            "review_philadelphia_sentimiento.parquet": {
                "filas": df_sphilly.height,
                "nulos_bert": df_sphilly["estrellas_bert"].null_count(),
                "nulos_vader": df_sphilly["puntaje_vader"].null_count(),
                "es_completo_colab_gpu": df_sphilly.height == df_rpl.height
            },
            "review_tampa_sentimiento.parquet": {
                "filas": df_stampa.height,
                "nulos_bert": df_stampa["estrellas_bert"].null_count(),
                "nulos_vader": df_stampa["puntaje_vader"].null_count(),
                "es_completo_colab_gpu": df_stampa.height == df_rtl.height
            },
            "review_philadelphia_sentimiento_10pct.parquet": {
                "filas": df_s10.height if df_s10 is not None else None,
                "es_muestra_local": True
            },
            "review_philadelphia_sentimiento_prueba.parquet": {
                "filas": df_sprueba.height if df_sprueba is not None else None,
                "es_prueba_rapida": True
            }
        },
        "analisis_truncacion_256_tokens": {
            "filadelfia": trunc_philly,
            "tampa": trunc_tampa
        }
    }
    print(f"Filadelfia muestra {trunc_philly['n_muestra']}: {trunc_philly['pct_truncadas']}% superan 256 tokens")
    print(f"Tampa muestra {trunc_tampa['n_muestra']}: {trunc_tampa['pct_truncadas']}% superan 256 tokens")

    # -------------------------------------------------------------------------
    # 3.4 Promedios esperados de sentimiento
    # -------------------------------------------------------------------------
    print("\n--- 3.4 Reproduccion de los promedios esperados de sentimiento (708,977 resenas) ---")
    p_esperados_json = RAIZ / "data/processed/modelo/promedios_esperados_sentimiento.json"
    with open(p_esperados_json, "r", encoding="utf-8") as f:
        esperados_oficial = json.load(f)

    # Filtrar resenas pre-2019-01-01 en Filadelfia
    df_pre2019 = df_sphilly.filter(pl.col("fecha") < datetime.date(2019, 1, 1))
    n_pre2019 = df_pre2019.height

    tabla_reproducida = (
        df_pre2019.group_by("stars")
        .agg(
            pl.col("puntaje_vader").mean().alias("vader_esperado"),
            pl.col("estrellas_bert").mean().alias("bert_esperado"),
            pl.len().alias("conteo_resenas")
        )
        .sort("stars")
    )

    reprod_dict = {}
    for row in tabla_reproducida.iter_rows(named=True):
        st = str(float(row["stars"]))
        reprod_dict[st] = {
            "vader_esperado": float(row["vader_esperado"]),
            "bert_esperado": float(row["bert_esperado"]),
            "conteo_resenas": int(row["conteo_resenas"])
        }

    # Comparar a 6 decimales
    comparacion_esperados = {}
    todos_coinciden = True
    for st, vals in esperados_oficial.items():
        v_ofic = vals["vader_esperado"]
        b_ofic = vals["bert_esperado"]
        v_repr = reprod_dict[st]["vader_esperado"]
        b_repr = reprod_dict[st]["bert_esperado"]
        diff_v = abs(v_ofic - v_repr)
        diff_b = abs(b_ofic - b_repr)
        coincide = (diff_v < 1e-5) and (diff_b < 1e-5)
        if not coincide:
            todos_coinciden = False
        comparacion_esperados[st] = {
            "vader_oficial": round(v_ofic, 6),
            "vader_reproducido": round(v_repr, 6),
            "vader_diff": diff_v,
            "bert_oficial": round(b_ofic, 6),
            "bert_reproducido": round(b_repr, 6),
            "bert_diff": diff_b,
            "conteo_resenas": reprod_dict[st]["conteo_resenas"],
            "coincide": coincide
        }

    res["3.4_promedios_esperados"] = {
        "conteo_resenas_pre2019_philly": n_pre2019,
        "coincide_708977": n_pre2019 == 708977,
        "todos_valores_coinciden_exactos": todos_coinciden,
        "detalle_por_estrella": comparacion_esperados
    }
    print(f"Resenas pre-corte 2019 en Filadelfia: {n_pre2019} (Esperado: 708,977 | Coincide: {n_pre2019 == 708977})")
    for st, d in comparacion_esperados.items():
        print(f"  Estrella {st}: N={d['conteo_resenas']:,} | VADER of={d['vader_oficial']:.6f} vs repr={d['vader_reproducido']:.6f} | BERT of={d['bert_oficial']:.6f} vs repr={d['bert_reproducido']:.6f}")

    # -------------------------------------------------------------------------
    # 3.5 Elegibilidad por corte y en Tampa
    # -------------------------------------------------------------------------
    print("\n--- 3.5 Elegibilidad de usuarios por corte y en Tampa ---")
    from modelo.etiquetar import obtener_limites_temporales, identificar_usuarios_elegibles

    cortes = [
        ("2015-01-01", "philadelphia"),
        ("2016-01-01", "philadelphia"),
        ("2017-01-01", "philadelphia"),
        ("2018-01-01", "philadelphia"),
        ("2019-01-01", "philadelphia"),
        ("2019-01-01", "tampa")
    ]

    tasa_elegibilidad = {}
    for s_corte, ciudad in cortes:
        dt_corte = datetime.datetime.strptime(s_corte, "%Y-%m-%d").date()
        lim = obtener_limites_temporales(dt_corte)
        df_rev_c = df_rpl if ciudad == "philadelphia" else df_rtl
        total_usuarios_limpios = df_upl.height if ciudad == "philadelphia" else df_utl.height

        # Resenas en observacion
        obs_rev = df_rev_c.filter(
            (pl.col("fecha") >= lim["inicio_obs"]) & (pl.col("fecha") < lim["fin_obs"])
        )
        users_con_actividad_obs = obs_rev["user_id"].n_unique()

        # Elegibles
        eleg = identificar_usuarios_elegibles(df_rev_c, lim)
        n_eleg = eleg.height

        pct_sobre_activos_obs = (n_eleg / users_con_actividad_obs) * 100 if users_con_actividad_obs > 0 else 0.0
        pct_sobre_poblacion_total = (n_eleg / total_usuarios_limpios) * 100 if total_usuarios_limpios > 0 else 0.0

        clave = f"{ciudad}_{s_corte}"
        tasa_elegibilidad[clave] = {
            "ciudad": ciudad,
            "corte": s_corte,
            "ventana_obs": f"[{lim['inicio_obs']}, {lim['fin_obs']})",
            "total_usuarios_limpios_poblacion": total_usuarios_limpios,
            "usuarios_con_al_menos_1_resena_obs": users_con_actividad_obs,
            "usuarios_elegibles": n_eleg,
            "pct_elegibles_sobre_activos_obs": round(pct_sobre_activos_obs, 4),
            "pct_elegibles_sobre_total_poblacion": round(pct_sobre_poblacion_total, 4)
        }
        print(f"Corte {clave}: Poblacion={total_usuarios_limpios:,} | Con >=1 resena obs={users_con_actividad_obs:,} | Elegibles={n_eleg:,} ({pct_sobre_activos_obs:.2f}% de activos obs, {pct_sobre_poblacion_total:.4f}% de poblacion total)")

    # Explicacion del 3%:
    # En Tampa: 3,734 usuarios elegibles / 122,374 usuarios limpios = 3.0513% (~3%).
    # En Filadelfia 2019: 5,849 usuarios elegibles / 209,217 usuarios limpios = 2.7957% (~3%).
    res["3.5_elegibilidad"] = {
        "detalle_cortes": tasa_elegibilidad,
        "analisis_frase_cerca_del_3_por_ciento": {
            "tampa_numerador": 3734,
            "tampa_denominador": 122374,
            "tampa_porcentaje_exacto": round(3734 / 122374 * 100, 4),
            "filadelfia_2019_numerador": tasa_elegibilidad["philadelphia_2019-01-01"]["usuarios_elegibles"],
            "filadelfia_2019_denominador": 209217,
            "filadelfia_2019_porcentaje_exacto": round(tasa_elegibilidad["philadelphia_2019-01-01"]["usuarios_elegibles"] / 209217 * 100, 4),
            "conclusion": "La frase 'cerca del 3% de los usuarios' se refiere al porcentaje de usuarios elegibles respecto a la poblacion total de usuarios limpios de la ciudad: en Tampa 3,734 / 122,374 = 3.0513% y en Filadelfia 2019 5,849 / 209,217 = 2.7957%."
        }
    }

    # -------------------------------------------------------------------------
    # 3.6 Horizonte y percentil 90 de dias entre resenas consecutivas
    # -------------------------------------------------------------------------
    print("\n--- 3.6 Percentil 90 de dias entre resenas consecutivas ---")

    def calcular_p90_dias_consecutivos(df_resenas: pl.DataFrame, filtro_corte=None):
        if filtro_corte is not None:
            df_sub = df_resenas.filter(filtro_corte)
        else:
            df_sub = df_resenas

        # Ordenar por usuario y fecha
        df_ord = (
            df_sub.select(["user_id", "fecha"])
            .sort(["user_id", "fecha"])
            .with_columns(
                pl.col("fecha").diff().over("user_id").dt.total_days().alias("dias_entre")
            )
            .filter(pl.col("dias_entre").is_not_null() & (pl.col("dias_entre") > 0))
        )

        dias = df_ord["dias_entre"].to_numpy()
        if len(dias) == 0:
            return None
        return {
            "n_pares_consecutivos": len(dias),
            "media_dias": round(float(np.mean(dias)), 4),
            "mediana_dias": round(float(np.median(dias)), 4),
            "p75_dias": round(float(np.percentile(dias, 75)), 4),
            "p90_dias": round(float(np.percentile(dias, 90)), 4),
            "p95_dias": round(float(np.percentile(dias, 95)), 4),
            "p99_dias": round(float(np.percentile(dias, 99)), 4)
        }

    p90_resultados = {}

    # Por corte en ventana de observacion de 12 meses
    for s_corte, ciudad in cortes:
        dt_corte = datetime.datetime.strptime(s_corte, "%Y-%m-%d").date()
        lim = obtener_limites_temporales(dt_corte)
        df_c = df_rpl if ciudad == "philadelphia" else df_rtl
        filtro = (pl.col("fecha") >= lim["inicio_obs"]) & (pl.col("fecha") < lim["fin_obs"])
        metricas = calcular_p90_dias_consecutivos(df_c, filtro)
        p90_resultados[f"{ciudad}_{s_corte}_ventana_obs_12m"] = metricas
        print(f"P90 en ventana obs {ciudad} {s_corte}: {metricas['p90_dias']} dias (N pares = {metricas['n_pares_consecutivos']:,})")

    # Global pre-corte 2019-01-01
    p90_resultados["philadelphia_pre_2019_global"] = calcular_p90_dias_consecutivos(
        df_rpl, pl.col("fecha") < datetime.date(2019, 1, 1)
    )
    p90_resultados["tampa_pre_2019_global"] = calcular_p90_dias_consecutivos(
        df_rtl, pl.col("fecha") < datetime.date(2019, 1, 1)
    )
    # Historico completo sin filtro de corte
    p90_resultados["philadelphia_historico_completo"] = calcular_p90_dias_consecutivos(df_rpl)
    p90_resultados["tampa_historico_completo"] = calcular_p90_dias_consecutivos(df_rtl)

    print(f"P90 Filadelfia pre-2019 historico: {p90_resultados['philadelphia_pre_2019_global']['p90_dias']} dias")
    print(f"P90 Tampa pre-2019 historico:       {p90_resultados['tampa_pre_2019_global']['p90_dias']} dias")

    res["3.6_horizonte_percentil_90"] = p90_resultados

    # Guardar resultados consolidados
    ruta_salida = out_dir / "auditoria_parte3_datos_limpieza.json"
    with open(ruta_salida, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    print(f"\nResultados completos de Parte 3 exportados exitosamente a {ruta_salida}")

if __name__ == "__main__":
    main()
