import hashlib
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

def calc_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

# Artefactos y hashes declarados en documentos oficiales
DECLARADOS = {
    "preregistro_tampa.json": {
        "ruta": RAIZ / "preregistro_tampa.json",
        "declarado_reporte_final": "d747c251321f9e3b06f913b4ca46e6a3efcd38f958379c81779640b7b6548141",
        "declarado_anexo": None,
        "declarado_readme": "d747c251321f9e3b06f913b4ca46e6a3efcd38f958379c81779640b7b6548141"
    },
    "preregistro_tampa_v2.json": {
        "ruta": RAIZ / "preregistro_tampa_v2.json",
        "declarado_reporte_final": "8a5398a4b228744478de5e051c90a7422b58c9e18a258cc6af7302afcdd5e2e6",
        "declarado_anexo": None,
        "declarado_readme": "8a5398a4da5be95781a7b48325a7a72661005ca773eb97738f65ff17b2b0e2e6"  # Notar discrepancia reportada C1
    },
    "erratas_faseA2.md": {
        "ruta": RAIZ / "erratas_faseA2.md",
        "declarado_reporte_final": "e12ad965707bdfaf30b5424dbcbb299baea0c23afa10e7beaa56e0a9cc3af77a",
        "declarado_anexo": None
    },
    "documentos/reporte_faseA2.md": {
        "ruta": RAIZ / "documentos/reporte_faseA2.md",
        "declarado_reporte_final": "3a553fae5dd0b3e6c2748da937667fffe9443217462bb01c51e06fa99d5da671",
        "declarado_anexo": None
    },
    "documentos/reporte_tampa.md": {
        "ruta": RAIZ / "documentos/reporte_tampa.md",
        "declarado_reporte_final": "b4e113822c5aadae82889afdd53c7a90f1d9df0c77ad336871bd4f21a45fee8f",
        "declarado_anexo": None
    },
    "data/processed/modelo/resultados_final.json": {
        "ruta": RAIZ / "data/processed/modelo/resultados_final.json",
        "declarado_reporte_final": "09f94fed461ecb9cd2b14230c1bd6b272769cdc8e44b827c31be07425b7b6241",
        "declarado_anexo": None
    },
    "data/processed/modelo/dataset_entrenamiento_multicorte_philadelphia.parquet": {
        "ruta": RAIZ / "data/processed/modelo/dataset_entrenamiento_multicorte_philadelphia.parquet",
        "declarado_reporte_final": "43232bbdca1b092fb138ffef752763ff444cfa068e2bdf27ff333795b5974cfc",
        "declarado_anexo": None
    },
    "data/processed/modelo/dataset_multicorte_philadelphia_completo.parquet": {
        "ruta": RAIZ / "data/processed/modelo/dataset_multicorte_philadelphia_completo.parquet",
        "declarado_reporte_final": "a97d39a34bc3d4fc685ce09b9f5d37446ecbc70e137452601c4e7ce2cf10bcce",
        "declarado_anexo": None
    },
    "data/processed/modelo/dataset_prueba_tampa.parquet": {
        "ruta": RAIZ / "data/processed/modelo/dataset_prueba_tampa.parquet",
        "declarado_reporte_final": "1d5ce3720cda25959c75cb9782854419e57ec16fcf0fb52ee6e1d3ad99c5baab",
        "declarado_anexo": None
    },
    "data/processed/modelo/modelos_entrenados/modelo_100_m1.json": {
        "ruta": RAIZ / "data/processed/modelo/modelos_entrenados/modelo_100_m1.json",
        "declarado_reporte_final": "fc469da63be6032ad4652183a4d6b116c001826b4f847c9065d003fbf33d6d4a",
        "declarado_anexo": None
    },
    "data/processed/modelo/modelos_entrenados/modelo_100_m2.json": {
        "ruta": RAIZ / "data/processed/modelo/modelos_entrenados/modelo_100_m2.json",
        "declarado_reporte_final": "85f5a48f0f2bc453edbbdac0aba4940546de524197b211dd9e76bba4268b8283",
        "declarado_anexo": None
    },
    "data/processed/modelo/modelos_entrenados/modelo_100_m3.json": {
        "ruta": RAIZ / "data/processed/modelo/modelos_entrenados/modelo_100_m3.json",
        "declarado_reporte_final": "59149161cc3d4f6d9ed825e4ffdd310a2b1dfb88e541e28923685b34e2c8ca15",
        "declarado_anexo": None
    },
    "data/processed/modelo/modelos_entrenados/m1_xgboost_base.joblib": {
        "ruta": RAIZ / "data/processed/modelo/modelos_entrenados/m1_xgboost_base.joblib",
        "declarado_reporte_final": "c30dcf2cf5b68aa4fa48d79058bfe0e12760a927efc9e7828f09d8469a9b2075",
        "declarado_anexo": None
    },
    "data/processed/modelo/modelos_entrenados/modelo_80_m1.json": {
        "ruta": RAIZ / "data/processed/modelo/modelos_entrenados/modelo_80_m1.json",
        "declarado_reporte_final": "094fcc7f8ae6dc2d8f69d658340eeb0bc6d77ccde12f0ce1edfb37eee35011ad",
        "declarado_anexo": None
    },
    "data/processed/modelo/modelos_entrenados/venn_abers_m1.joblib": {
        "ruta": RAIZ / "data/processed/modelo/modelos_entrenados/venn_abers_m1.joblib",
        "declarado_reporte_final": "accfb39a3438fee418c7a9d54975f6f7d52653a3b49ffeabd176da7e2661c911",
        "declarado_anexo": None
    },
    "data/processed/modelo/modelos_entrenados/calibrador_isotonico_m1.joblib": {
        "ruta": RAIZ / "data/processed/modelo/modelos_entrenados/calibrador_isotonico_m1.joblib",
        "declarado_reporte_final": "e9e96455c327fb762b4b1dbccacb58343ec078d7a8d94695789de990d137b880",
        "declarado_anexo": None
    },
    "data/processed/modelo/modelos_entrenados/bootstrap_200_modelos_m1.zip": {
        "ruta": RAIZ / "data/processed/modelo/modelos_entrenados/bootstrap_200_modelos_m1.zip",
        "declarado_reporte_final": "f4192ba4c9c159175677e917482c65d511bb36875bbc68bc64fbca2bf6975fc1",
        "declarado_anexo": None
    },
    "data/processed/modelo/predicciones_bootstrap_validacion_200.parquet": {
        "ruta": RAIZ / "data/processed/modelo/predicciones_bootstrap_validacion_200.parquet",
        "declarado_reporte_final": "8987b68d4537646cf998e1b8f4307cdb714195fc8785773e7dc984751dcc7515",
        "declarado_anexo": None
    },
    "scripts/01_fase_a_ejecucion_base.py": {
        "ruta": RAIZ / "scripts/01_fase_a_ejecucion_base.py",
        "declarado_reporte_final": "25f41418dbde7a749ce1ffbbbe40a6d3675c34d8d85f251326b15c35034db7f5",
        "declarado_anexo": None
    },
    "scripts/02_fase_a2_diagnostico_e4.py": {
        "ruta": RAIZ / "scripts/02_fase_a2_diagnostico_e4.py",
        "declarado_reporte_final": "51de6fbae58e5ec0e2c56c4513269a3dd651e80aa55335b02a3e9dfc5408045b",
        "declarado_anexo": None
    },
    "scripts/03_fase_a2_evaluacion_e2_isotonica.py": {
        "ruta": RAIZ / "scripts/03_fase_a2_evaluacion_e2_isotonica.py",
        "declarado_reporte_final": "0a4c7368df3c9b81e79eeb216b022af93da084459ee8f1421bd993a36cf6a284",
        "declarado_anexo": None
    },
    "scripts/04_fase_a2_analisis_e3_e5_e6.py": {
        "ruta": RAIZ / "scripts/04_fase_a2_analisis_e3_e5_e6.py",
        "declarado_reporte_final": "2c2a093cde7b4f59a10e2630bedb7c6b07bd9c1a255a44146a92c4379cb36581",
        "declarado_anexo": None
    },
    "scripts/05_fase_a2_analisis_e7_ancho_actividad.py": {
        "ruta": RAIZ / "scripts/05_fase_a2_analisis_e7_ancho_actividad.py",
        "declarado_reporte_final": "3680dc93355658eebd0a27d1cb3dd047e4c9ec5b40bf1e52761d7630c7039ccf",
        "declarado_anexo": None
    },
    "scripts/06_fase_a2_exportar_artefactos_e9_preregistro_v2.py": {
        "ruta": RAIZ / "scripts/06_fase_a2_exportar_artefactos_e9_preregistro_v2.py",
        "declarado_reporte_final": "28e428e0f8922729f54385fdddeaf9c0ba32ac6f5972984d1b559aae2ba87fd2",
        "declarado_anexo": None
    },
    "scripts/07_verificacion_rapida_hashes.py": {
        "ruta": RAIZ / "scripts/07_verificacion_rapida_hashes.py",
        "declarado_reporte_final": "e69ba35678484ba7bf48ef1b73e5804369e4695015b6d5733f389da6d0b9856f",
        "declarado_anexo": None
    },
    "scripts/08_calcular_hash_erratas.py": {
        "ruta": RAIZ / "scripts/08_calcular_hash_erratas.py",
        "declarado_reporte_final": "f72cf0e73f8dea0ffb13c1c382cf4a12f5379b7d8d2bb334360c456e7fe8874b",
        "declarado_anexo": None
    },
    "scripts/09_fase_b_evaluacion_tampa.py": {
        "ruta": RAIZ / "scripts/09_fase_b_evaluacion_tampa.py",
        "declarado_reporte_final": "c4f522eea2cd6996f4b0845e2834aa471d229fb15ecc713d5674a3748dce34aa",
        "declarado_anexo": None
    },
    "scripts/10_calcular_hash_script09.py": {
        "ruta": RAIZ / "scripts/10_calcular_hash_script09.py",
        "declarado_reporte_final": "dc700ba9aa30c1b24c5639626bb4c6c512f4d3ad04aad999b6e78717bc9059ee",
        "declarado_anexo": None
    },
    "scripts/11_verificacion_hashes_pre_ejecucion.py": {
        "ruta": RAIZ / "scripts/11_verificacion_hashes_pre_ejecucion.py",
        "declarado_reporte_final": "f439e39a126e9b0517806e499408513ca5212cb84691201c1afb1642dfb94019",
        "declarado_anexo": None
    },
    "scripts/12_resumen_hashes_finales.py": {
        "ruta": RAIZ / "scripts/12_resumen_hashes_finales.py",
        "declarado_reporte_final": "7a1645e9999086fce8f3e5b3ee28e08d667c4ee00b848c4cf1b87a80b7c126ec",
        "declarado_anexo": None
    },
    "scripts/14_investigar_inconsistencias.py": {
        "ruta": RAIZ / "scripts/14_investigar_inconsistencias.py",
        "declarado_reporte_final": None,
        "declarado_anexo": "88e5dd469f36f6d0f507b5a5b5129c542713f0a35ee102607172ec258bbd78eb"
    },
    "scripts/15_investigar_origen_markdown.py": {
        "ruta": RAIZ / "scripts/15_investigar_origen_markdown.py",
        "declarado_reporte_final": None,
        "declarado_anexo": "fb487c8cae5520a7b4ddfeae5f11ce729c1935639d67e5a07204eb8a6233dffb"
    },
    "scripts/16_investigar_m1_previo_y_columnas.py": {
        "ruta": RAIZ / "scripts/16_investigar_m1_previo_y_columnas.py",
        "declarado_reporte_final": None,
        "declarado_anexo": "1e95cf07fc2256dfeb94f48416caab2b0f4ba389b3bc1ee247072f8a42eb6326"
    },
    "scripts/17_experimento_monocorte_vs_multicorte.py": {
        "ruta": RAIZ / "scripts/17_experimento_monocorte_vs_multicorte.py",
        "declarado_reporte_final": None,
        "declarado_anexo": "0523e1ca8ea82ea5fb635a9f2430ce6fba6eebf23901b0f590fc302eb03531b6"
    },
    "scripts/18_investigar_cv_etapa3_y_usuarios_tampa.py": {
        "ruta": RAIZ / "scripts/18_investigar_cv_etapa3_y_usuarios_tampa.py",
        "declarado_reporte_final": None,
        "declarado_anexo": "6ae9958019313dbfe0d01d51f28b499fb4eb851c272bc916fc32df9ecbc81ce6"
    }
}

def main():
    resultados = {}
    print("=" * 100)
    print("AUDITORIA FORENSE: VERIFICACION DE HASHES SHA-256 DE ARTEFACTOS Y SCRIPTS")
    print("=" * 100)

    for clave, item in DECLARADOS.items():
        p = item["ruta"]
        if not p.exists():
            print(f"[-] {clave:70s} NO EXISTE")
            resultados[clave] = {"existe": False}
            continue

        real_hash = calc_sha256(p)
        dec_rf = item.get("declarado_reporte_final")
        dec_an = item.get("declarado_anexo")
        dec_rm = item.get("declarado_readme")

        coincide_rf = (real_hash == dec_rf) if dec_rf else None
        coincide_an = (real_hash == dec_an) if dec_an else None
        coincide_rm = (real_hash == dec_rm) if dec_rm else None

        estado = "OK"
        if dec_rf and not coincide_rf:
            estado = "DISCREPANCIA_REPORTE_FINAL"
        elif dec_an and not coincide_an:
            estado = "DISCREPANCIA_ANEXO"
        elif dec_rm and not coincide_rm:
            estado = "DISCREPANCIA_README"

        print(f"[{'OK' if 'DISCREPANCIA' not in estado else 'FAIL'}] {clave}")
        print(f"     Real:       {real_hash}")
        if dec_rf:
            print(f"     Rep. Final: {dec_rf} -> {'COINCIDE' if coincide_rf else 'DIFIERE'}")
        if dec_an:
            print(f"     Anexo:      {dec_an} -> {'COINCIDE' if coincide_an else 'DIFIERE'}")
        if dec_rm:
            print(f"     README:     {dec_rm} -> {'COINCIDE' if coincide_rm else 'DIFIERE'}")

        resultados[clave] = {
            "existe": True,
            "real_sha256": real_hash,
            "declarado_reporte_final": dec_rf,
            "coincide_reporte_final": coincide_rf,
            "declarado_anexo": dec_an,
            "coincide_anexo": coincide_an,
            "declarado_readme": dec_rm,
            "coincide_readme": coincide_rm,
            "estado": estado
        }

    out_dir = RAIZ / "documentos/auditoria_forense"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "hashes_verificados.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)

    print("\nResultados exportados a documentos/auditoria_forense/hashes_verificados.json")

if __name__ == "__main__":
    main()
