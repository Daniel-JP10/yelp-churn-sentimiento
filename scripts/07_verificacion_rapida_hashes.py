import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from pathlib import Path
RAIZ = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
sys.path.insert(0, str(RAIZ))

import hashlib

def calc_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

ruta_v1 = RAIZ / "preregistro_tampa.json"
ruta_v2 = RAIZ / "preregistro_tampa_v2.json"

hash_v1 = calc_sha256(ruta_v1)
hash_v2 = calc_sha256(ruta_v2)

esperado_v1 = "d747c251321f9e3b06f913b4ca46e6a3efcd38f958379c81779640b7b6548141"
esperado_v2 = "8a5398a4b228744478de5e051c90a7422b58c9e18a258cc6af7302afcdd5e2e6"

print("="*80)
print("COMPROBACIÓN CRIPTOGRÁFICA DE HASHES SHA-256")
print("="*80)
print(f"Hash v1 actual:    {hash_v1}")
print(f"Hash v1 esperado:  {esperado_v1}")
print(f"¿v1 Coincide?:     {hash_v1 == esperado_v1}")
print("-" * 80)
print(f"Hash v2 actual:    {hash_v2}")
print(f"Hash v2 esperado:  {esperado_v2}")
print(f"¿v2 Coincide?:     {hash_v2 == esperado_v2}")
print("="*80)
