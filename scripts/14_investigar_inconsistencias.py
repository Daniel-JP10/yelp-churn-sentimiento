import json
import numpy as np
import pandas as pd
from pathlib import Path

raiz = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
with open(raiz / "data/processed/modelo/resultados_final.json", "r", encoding="utf-8") as f:
    res = json.load(f)

print("=== M1 EN RESULTADOS_FINAL.JSON ===")
m1_cal = res["B3_calibracion"]["M1"]
print(f"p_media en resumen: {m1_cal['p_media']:.6f} ({m1_cal['p_media']*100:.2f}%)")
print(f"ece en resumen:     {m1_cal['ece_10_deciles']:.6f}")

tabla = m1_cal["tabla_fiabilidad"]
p_medias_tabla = []
ns = []
tasas = []
eces_tabla = []

print("\nDeciles en JSON:")
for row in tabla:
    n_d = row["n"]
    p_d = row["p_media"]
    y_d = row["tasa_real"]
    ns.append(n_d)
    p_medias_tabla.append(p_d)
    tasas.append(y_d)
    eces_tabla.append(abs(p_d - y_d) * n_d)
    print(f"  {row['decil']}: n={n_d}, p_media={p_d:.6f} ({p_d*100:.2f}%), tasa_real={y_d:.6f} ({y_d*100:.2f}%)")

p_media_ponderada = np.average(p_medias_tabla, weights=ns)
ece_recalculado = sum(eces_tabla) / sum(ns)

print(f"\nMedia ponderada de p_media de la tabla: {p_media_ponderada:.6f} ({p_media_ponderada*100:.2f}%)")
print(f"ECE recalculado desde la tabla:        {ece_recalculado:.6f} ({ece_recalculado*100:.2f} pp)")

print("\n=== REVISANDO OTROS MODELOS ===")
for m in ["M2", "M3", "M1_previo"]:
    m_cal = res["B3_calibracion"][m]
    tab = m_cal["tabla_fiabilidad"]
    p_pond = np.average([r["p_media"] for r in tab], weights=[r["n"] for r in tab])
    print(f"{m}: p_media resumen={m_cal['p_media']:.6f}, p_media ponderada tabla={p_pond:.6f}")
