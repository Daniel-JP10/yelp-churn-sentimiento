import json
import pandas as pd
import polars as pl
from pathlib import Path

raiz = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
dir_salida = raiz / "data/processed/modelo"

# 1. Inspeccionar dataset de Tampa
df_tampa = pd.read_parquet(dir_salida / "dataset_prueba_tampa.parquet")
print(f"Tampa parquet shape: {df_tampa.shape}")
print(f"Tampa usuarios únicos: {df_tampa['user_id'].nunique()}")

# 2. ¿De dónde pudo salir 1970?
# Revisemos si hay algún archivo parquet o csv en el repo con 1970 filas
for p in dir_salida.glob("*.parquet"):
    df_p = pl.read_parquet(p)
    print(f"  {p.name}: {df_p.shape}")

# 3. Revisar script de Etapa 3 respecto al agrupamiento por user_id
ruta_etapa3 = Path("C:/Users/andre/.gemini/antigravity-ide/brain/70d6e713-1abc-4995-be2d-ac4cb32127a0/scratch/ejecutar_etapa3_modelado.py")
if ruta_etapa3.exists():
    texto_e3 = ruta_etapa3.read_text(encoding="utf-8")
    lineas_sgkf = [l for l in texto_e3.splitlines() if "StratifiedGroupKFold" in l or "split(" in l or "groups=" in l]
    print("\n--- LÍNEAS DE VALIDACIÓN CRUZADA EN ETAPA 3 ---")
    for l in lineas_sgkf[:15]:
        print(f"  {l}")

# 4. Verificar usuarios únicos en train multicorte
df_train = pd.read_parquet(dir_salida / "dataset_entrenamiento_multicorte_philadelphia.parquet")
print(f"\nTrain multicorte shape: {df_train.shape}")
print(f"Train multicorte user_id únicos: {df_train['user_id'].nunique()}")
