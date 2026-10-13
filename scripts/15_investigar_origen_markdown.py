import json
import numpy as np
from pathlib import Path

raiz = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
with open(raiz / "data/processed/modelo/resultados_final.json", "r", encoding="utf-8") as f:
    res = json.load(f)

print("--- TABLA EN MARKDOWN REPORTADA ---")
# D1: p=7.91, y=5.88
# D2: p=17.51, y=15.82
# D3: p=26.69, y=26.27
# D4: p=34.93, y=34.49
# D5: p=41.52, y=39.95
# D6: p=46.85, y=43.70
# D7: p=52.26, y=52.41
# D8: p=58.62, y=57.91
# D9: p=65.65, y=63.54
# D10: p=74.40, y=67.11

for m in res["B3_calibracion"]:
    tab = res["B3_calibracion"][m]["tabla_fiabilidad"]
    d1 = tab[0]
    d10 = tab[9]
    print(f"\nModelo {m}:")
    print(f"  D1:  p={d1['p_media']*100:.2f}%, y={d1['tasa_real']*100:.2f}%, fugas={d1['fugas']}")
    print(f"  D10: p={d10['p_media']*100:.2f}%, y={d10['tasa_real']*100:.2f}%, fugas={d10['fugas']}")
