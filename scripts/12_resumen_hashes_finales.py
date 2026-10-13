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
    archivos = [
        "erratas_faseA2.md",
        "preregistro_tampa.json",
        "preregistro_tampa_v2.json",
        "documentos/reporte_tampa.md",
        "data/processed/modelo/resultados_final.json",
        "scripts/08_calcular_hash_erratas.py",
        "scripts/09_fase_b_evaluacion_tampa.py",
        "scripts/10_calcular_hash_script09.py",
        "scripts/11_verificacion_hashes_pre_ejecucion.py"
    ]
    print("--- HASHES FINALES ---")
    for a in archivos:
        p = raiz / a
        if p.exists():
            print(f"{a:45s}: {calc_sha256(p)}")
        else:
            print(f"{a:45s}: NO EXISTE")
