import hashlib
from pathlib import Path

def calcular_sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

if __name__ == "__main__":
    raiz = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
    
    ruta_erratas = raiz / "erratas_faseA2.md"
    hash_erratas = calcular_sha256(ruta_erratas)
    print(f"SHA-256(erratas_faseA2.md) = {hash_erratas}")
    
    # Verificaciones de inmutabilidad
    h_v1 = calcular_sha256(raiz / "preregistro_tampa.json")
    h_v2 = calcular_sha256(raiz / "preregistro_tampa_v2.json")
    print(f"SHA-256(preregistro_tampa.json)    = {h_v1}")
    print(f"SHA-256(preregistro_tampa_v2.json) = {h_v2}")
    
    assert h_v1 == "d747c251321f9e3b06f913b4ca46e6a3efcd38f958379c81779640b7b6548141", "Error: v1 modificado"
    assert h_v2 == "8a5398a4b228744478de5e051c90a7422b58c9e18a258cc6af7302afcdd5e2e6", "Error: v2 modificado"
    print("VERIFICACION INMUTABILIDAD OK.")
