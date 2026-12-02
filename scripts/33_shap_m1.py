"""
Script 33: Interpretación de MODELO-100 M1 con SHAP (Figura 3 del paper).

- TreeSHAP nativo de XGBoost (pred_contribs=True), sin dependencias nuevas.
- Conjuntos: Tampa (N = 3,734) y validación de Filadelfia (corte 2019-01-01, split = val, N = 1,170).
- Importancia = media de |SHAP| (escala logit) como % del total; también por grupos de la Tabla 1.
- Sentido del efecto = correlación de Spearman entre el valor de la variable y su SHAP.
- Análisis diagnóstico posterior a la evaluación oficial: no modifica ningún modelo.
- Registro formal de la lectura de Tampa en registro_lecturas_tampa.jsonl.
Salidas: resultados_shap_m1.json y figura3.png en la raíz del repositorio.
"""

import datetime
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import xgboost as xgb
from matplotlib.patches import Patch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parent.parent
DIR_MODELO = RAIZ / "data/processed/modelo"
REGISTRO_TAMPA_PATH = RAIZ / "documentos/auditoria_forense/registro_lecturas_tampa.jsonl"

# Mismo orden que el entrenamiento (el modelo nativo no guarda nombres de variables)
COLS_M1 = [
    "n_resenas_obs", "n_meses_obs", "n_negocios_obs",
    "stars_media_obs", "stars_std_obs", "stars_min_obs", "stars_max_obs",
    "stars_primera_obs", "stars_ultima_obs", "pendiente_stars_obs",
    "stars_delta_obs", "dias_activo_obs", "recencia_dias_obs",
    "n_resenas_previas", "antiguedad_primera_resena_dias",
    "intervalo_medio_resenas_dias_obs", "cadencia_mensual_obs",
    "ratio_negocios_unicos_obs", "ratio_obs_vs_total",
]
GRUPOS = {
    "Cadencia y actividad": ["n_resenas_obs", "n_meses_obs", "dias_activo_obs", "recencia_dias_obs",
                             "intervalo_medio_resenas_dias_obs", "cadencia_mensual_obs"],
    "Exploración e historial": ["n_negocios_obs", "ratio_negocios_unicos_obs", "n_resenas_previas",
                                "antiguedad_primera_resena_dias", "ratio_obs_vs_total"],
    "Calificación en estrellas": ["stars_media_obs", "stars_std_obs", "stars_min_obs", "stars_max_obs",
                                  "stars_primera_obs", "stars_ultima_obs", "stars_delta_obs", "pendiente_stars_obs"],
}
assert sorted(sum(GRUPOS.values(), [])) == sorted(COLS_M1)


def registrar_lectura_tampa(script: str, archivo: str, columnas: list[str], incluyo_etiqueta: bool, motivo: str):
    REGISTRO_TAMPA_PATH.parent.mkdir(parents=True, exist_ok=True)
    evento = {
        "timestamp": datetime.datetime.now().isoformat(),
        "script": script,
        "archivo": archivo,
        "columnas_leidas": columnas,
        "incluyo_etiqueta_fuga": incluyo_etiqueta,
        "motivo": motivo,
    }
    with open(REGISTRO_TAMPA_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(evento, ensure_ascii=False) + "\n")


def shap_conjunto(booster, df):
    X = df.select(COLS_M1).to_numpy().astype(np.float32)
    y = df["fuga"].to_numpy()
    d = xgb.DMatrix(X)
    p = booster.predict(d)
    contrib = booster.predict(d, pred_contribs=True)  # N x (19 + sesgo), escala logit
    assert np.allclose(contrib.sum(1), np.log(p / (1 - p)), atol=1e-3), "SHAP no suma al logit"
    phi = contrib[:, :-1]
    imp = np.abs(phi).mean(0)
    pct = imp / imp.sum() * 100
    orden = np.argsort(-imp)
    return {
        "n": int(len(y)),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "ranking": [
            {"variable": COLS_M1[i], "shap_abs_medio": round(float(imp[i]), 4), "pct": round(float(pct[i]), 2),
             "spearman_valor_vs_shap": round(float(spearmanr(X[:, i], phi[:, i]).statistic), 2)}
            for i in orden
        ],
        "grupos_pct": {g: round(float(sum(pct[COLS_M1.index(c)] for c in cs)), 2) for g, cs in GRUPOS.items()},
    }


def figura3(res, salida):
    grupo_de = {c: g for g, cs in GRUPOS.items() for c in cs}
    color = {"Cadencia y actividad": "#5a5a5a", "Exploración e historial": "#a6a6a6", "Calificación en estrellas": "#d9d9d9"}
    filas = res["ranking"][::-1]
    fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=220)
    for i, f in enumerate(filas):
        ax.barh(i, f["pct"], color=color[grupo_de[f["variable"]]], edgecolor="black", linewidth=0.8, height=0.75)
        ax.text(f["pct"] + 0.4, i, f"{f['pct']:.2f}%", va="center", fontsize=7)
    ax.set_yticks(range(len(filas)), [f["variable"] for f in filas], fontsize=7)
    ax.set_xlabel("Contribución media absoluta SHAP (% del total)", fontsize=8)
    ax.set_xlim(0, 32)
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(handles=[Patch(facecolor=color[g], edgecolor="black", label=f"{g} ({res['grupos_pct'][g]:.2f}%)") for g in GRUPOS],
              loc="lower right", fontsize=7, frameon=True)
    fig.tight_layout()
    fig.savefig(salida, dpi=220)


def main():
    booster = xgb.Booster()
    booster.load_model(DIR_MODELO / "modelos_entrenados/modelo_100_m1.json")

    ruta_tampa = DIR_MODELO / "dataset_prueba_tampa.parquet"
    tampa = pl.read_parquet(ruta_tampa, columns=COLS_M1 + ["fuga"])
    registrar_lectura_tampa("scripts/33_shap_m1.py", str(ruta_tampa.relative_to(RAIZ)), COLS_M1 + ["fuga"], True,
                            "Interpretación SHAP de MODELO-100 M1 (Figura 3); diagnóstico posterior, sin modificar modelos")
    val = pl.read_parquet(DIR_MODELO / "dataset_multicorte_philadelphia_completo.parquet").filter(
        (pl.col("split") == "val") & (pl.col("corte") == "2019-01-01"))
    assert val.height == 1170

    res = {"tampa": shap_conjunto(booster, tampa), "validacion_filadelfia": shap_conjunto(booster, val)}
    assert res["tampa"]["roc_auc"] == 0.7355 and res["validacion_filadelfia"]["roc_auc"] == 0.7455, "el modelo no reproduce el paper"
    res["orden_identico_en_ambos"] = [f["variable"] for f in res["tampa"]["ranking"]] == \
                                     [f["variable"] for f in res["validacion_filadelfia"]["ranking"]]
    s = tampa.select(["n_resenas_obs", "n_meses_obs"]).to_numpy()
    res["spearman_n_resenas_vs_n_meses_tampa"] = round(float(spearmanr(s[:, 0], s[:, 1]).statistic), 2)

    with open(RAIZ / "resultados_shap_m1.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    figura3(res["tampa"], RAIZ / "figura3.png")

    for nombre in ("tampa", "validacion_filadelfia"):
        r = res[nombre]
        print(f"{nombre}: N={r['n']} ROC-AUC={r['roc_auc']} grupos={r['grupos_pct']}")
    print("Orden idéntico en ambos conjuntos:", res["orden_identico_en_ambos"])


if __name__ == "__main__":
    main()
