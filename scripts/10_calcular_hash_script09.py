import hashlib
from pathlib import Path

def calc_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

if __name__ == "__main__":
    raiz = Path("c:/Proyectos personales/Proyecto Sistema de alertas para prediccion de fuga de clientes").resolve()
    s09 = raiz / "scripts/09_fase_b_evaluacion_tampa.py"
    h = calc_sha256(s09)
    print(f"SHA-256(scripts/09_fase_b_evaluacion_tampa.py) = {h}")
