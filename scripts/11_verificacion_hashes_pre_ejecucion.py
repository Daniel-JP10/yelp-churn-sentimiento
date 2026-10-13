import hashlib
import json
from pathlib import Path

def calc_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

if __name__ == "__main__":
    raiz = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
    dir_modelos = raiz / "data/processed/modelo/modelos_entrenados"
    
    # 1. Cargar preregistro_tampa_v2.json
    ruta_v2 = raiz / "preregistro_tampa_v2.json"
    h_v2 = calc_sha256(ruta_v2)
    print(f"SHA-256(preregistro_tampa_v2.json) = {h_v2}")
    assert h_v2 == "8a5398a4b228744478de5e051c90a7422b58c9e18a258cc6af7302afcdd5e2e6", "Discrepancia en preregistro v2"
    
    with open(ruta_v2, "r", encoding="utf-8") as f:
        prereg = json.load(f)
    
    hashes_v2 = prereg["artefactos_modelos"]
    
    modelos_a_verificar = [
        ("modelo_100_m1", dir_modelos / "modelo_100_m1.json"),
        ("modelo_100_m2", dir_modelos / "modelo_100_m2.json"),
        ("modelo_100_m3", dir_modelos / "modelo_100_m3.json"),
        ("modelo_80_m1", dir_modelos / "modelo_80_m1.json"),
        ("venn_abers_m1", dir_modelos / "venn_abers_m1.joblib"),
    ]
    
    print("\n--- Verificación de SHA-256 de Modelos vs Pre-registro v2 ---")
    todo_ok = True
    for clave, ruta_arch in modelos_a_verificar:
        h_disco = calc_sha256(ruta_arch)
        h_reg = hashes_v2[clave]["sha256"]
        coincide = (h_disco == h_reg)
        print(f"{clave:15s}:")
        print(f"  Disco:     {h_disco}")
        print(f"  Registrado: {h_reg}")
        print(f"  Estado:     {'COINCIDE EXACTO OK' if coincide else 'DISCREPANCIA ERROR'}")
        if not coincide:
            todo_ok = False
            
    assert todo_ok, "Fallo en la verificación de hashes de modelos"
    print("\nTODOS LOS HASHES DE MODELOS Y PRE-REGISTRO COINCIDEN AL 100%.")
